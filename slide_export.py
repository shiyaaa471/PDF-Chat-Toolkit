"""
slide_export.py
-----------------
Brings the "PDF to PPT converter" concept into the PDF Chat Toolkit as a
single command: /slides, run from inside a chat session, turns whatever
PDF you're currently talking to into a themed, editable .pptx deck.

This is deliberately a SEPARATE pass from the chat retrieval pipeline in
embedder.py/vector_store.py: chat retrieval wants many small, overlapping,
token-precise chunks (good for finding one specific relevant passage).
Slide generation wants the opposite -- a handful of large, non-overlapping
page-range sections (good for "what is this whole section about"). So this
file does its own lightweight page-range chunking rather than reusing the
VectorStore's fine-grained chunks.

SPEED: sections are summarized CONCURRENTLY (up to 5 at once), not one
at a time. For a large PDF (e.g. 600 pages -> 25-30 sections), the old
sequential version meant 25-30 round-trips end to end, each waiting for
the previous to finish, even though nothing about the API requires that
ordering. The rate limiter (rate_limiter.py) is thread-safe and shared
across all concurrent calls, so the real per-minute budget is still
respected -- this only removes wasted serial waiting, not the actual
free-tier limit.

Pipeline: PDF pages (already extracted) -> group into N page-ranges ->
ask Gemini to write an original title+bullets synopsis for each range,
concurrently -> hand the results (back in original order) to
pptx_style_helpers.build_ai_deck(), which renders them onto
theme_visuals.py's gradient+motif backgrounds and saves a real, editable
.pptx.
"""

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from pptx_style_helpers import build_ai_deck
from rate_limiter import SlidingWindowLimiter

_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
_MAX_CONCURRENT_SECTIONS = 5

# gemini-2.5-flash-lite's confirmed free tier is 15 requests/min; staying
# a little under that (13) leaves safety margin for gemini-3.5-flash-lite,
# whose exact published number wasn't available at writing. This limiter
# is thread-safe (see rate_limiter.py) and shared across every concurrent
# request below, so the real per-minute budget still holds even though
# calls now fire in parallel rather than one at a time.
_slides_limiter = SlidingWindowLimiter(max_per_window=13, window_seconds=60)


def _group_pages(pages, target_slides):
    """Splits the already-extracted page list into up to target_slides
    contiguous groups. Returns list of {"pages": [int,...], "text": str}."""
    total = len(pages)
    if total == 0:
        return []
    n_groups = max(1, min(target_slides, total))
    group_size = max(1, -(-total // n_groups))  # ceiling division

    groups = []
    for start in range(0, total, group_size):
        slab = pages[start:start + group_size]
        text = re.sub(r"\s+", " ", " ".join(p["text"] for p in slab)).strip()
        if text:
            groups.append({"pages": [p["page"] for p in slab], "text": text})
    return groups


def _system_prompt(language):
    language_line = (
        "Write the title and every bullet in Tamil (\u0ba4\u0bae\u0bbf\u0bb4\u0bcd)."
        if language == "ta"
        else "Write the title and every bullet in English."
    )
    return (
        "You summarize one section of a document into presentation-slide content. "
        "Write an ORIGINAL synopsis in your own words -- do not copy sentences verbatim. "
        + language_line + " "
        "Respond with ONLY a JSON object, no other text, in this exact shape: "
        '{"title": "short slide title (max 6 words)", '
        '"bullets": ["point 1", "point 2", "point 3"]} '
        "Use 3 to 4 bullets, each a single plain sentence under 20 words."
    )


def _summarize_section(client, text, language, max_chars=12000):
    from google.genai import types

    _slides_limiter.wait_if_needed(weight=1)
    response = client.models.generate_content(
        model=_MODEL,
        contents=text[:max_chars],
        config=types.GenerateContentConfig(
            system_instruction=_system_prompt(language),
            response_mime_type="application/json",
            max_output_tokens=400,
        ),
    )
    raw = (response.text or "").strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
        title = str(data.get("title", "Untitled"))[:80]
        bullets = [str(b)[:200] for b in data.get("bullets", [])][:5]
        if not bullets:
            raise ValueError("empty bullets")
        return title, bullets
    except (json.JSONDecodeError, ValueError):
        return "Section", [raw[:150]] if raw else ["(Couldn't summarize this section)"]


def _summarize_section_safe(client, text, language, max_chars=12000):
    """Wraps _summarize_section with a fallback for network/API-level
    errors too (not just JSON parsing), so one failed section can't abort
    the whole deck when many sections are running concurrently."""
    try:
        return _summarize_section(client, text, language, max_chars)
    except Exception:  # noqa: BLE001
        return "Section", ["(Couldn't summarize this section -- a network or API error occurred.)"]


def generate_slides(
    client,
    pages,
    pdf_path,
    output_path=None,
    target_slides=12,
    language="en",
    theme="aurora",
    progress_callback=None,
):
    """
    client: the same google.genai.Client already used for chat/embeddings.
    pages: the list of {"page": int, "text": str} from pdf_reader.extract_pages()
           -- pass in the same `pages` already extracted when the PDF was loaded,
           no need to re-read the file.
    Returns the output .pptx path.
    """
    groups = _group_pages(pages, target_slides)
    if not groups:
        raise ValueError("No extractable text to build slides from.")

    deck_title = os.path.splitext(os.path.basename(pdf_path))[0].replace("_", " ").title()

    total = len(groups)
    results = [None] * total
    completed = 0
    progress_lock = threading.Lock()

    def worker(index, group):
        nonlocal completed
        title, bullets = _summarize_section_safe(client, group["text"], language)
        results[index] = {"title": title, "bullets": bullets}
        with progress_lock:
            completed += 1
            if progress_callback:
                progress_callback(completed, total)

    with ThreadPoolExecutor(max_workers=min(_MAX_CONCURRENT_SECTIONS, total)) as executor:
        futures = [executor.submit(worker, i, g) for i, g in enumerate(groups)]
        for f in futures:
            f.result()  # re-raises anything unexpected; _summarize_section_safe already
                        # catches normal API/network errors, so this is a last-resort guard

    items = results

    if output_path is None:
        base = os.path.splitext(pdf_path)[0]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = f"{base}_slides_{timestamp}.pptx"

    subtitle = "AI-generated synopsis (Gemini)" if language == "en" else "Gemini \u2014 AI \u0b9a\u0bc1\u0bb0\u0bc1\u0b95\u0bcd\u0b95\u0bae\u0bcd"
    build_ai_deck(items, output_path, deck_title, subtitle, language=language, theme=theme)
    return output_path

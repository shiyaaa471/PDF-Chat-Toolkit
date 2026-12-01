"""
quiz_generator.py
-------------------
Generates a multiple-choice quiz from a PDF's content -- a third,
distinct AI capability alongside chat and slide generation. Reuses the
exact same page-range grouping and concurrent-request pattern as
slide_export.py: sections run through Gemini in parallel (not one at a
time), under the same thread-safe rate limiter, so a large PDF doesn't
mean a long wait just because it means more questions.
"""

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from rate_limiter import SlidingWindowLimiter

_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
_MAX_CONCURRENT = 5
_quiz_limiter = SlidingWindowLimiter(max_per_window=13, window_seconds=60)


def _group_pages(pages, num_sections):
    total = len(pages)
    if total == 0:
        return []
    num_sections = max(1, min(num_sections, total))
    group_size = max(1, -(-total // num_sections))  # ceiling division
    groups = []
    for start in range(0, total, group_size):
        slab = pages[start:start + group_size]
        text = re.sub(r"\s+", " ", " ".join(p["text"] for p in slab)).strip()
        if text:
            groups.append(text)
    return groups


def _system_prompt(questions_per_section, language):
    language_line = (
        "Write every question, option, and explanation in Tamil (\u0ba4\u0bae\u0bbf\u0bb4\u0bcd)."
        if language == "ta" else "Write everything in English."
    )
    return (
        f"You write multiple-choice quiz questions testing understanding of a section of a "
        f"document. Write exactly {questions_per_section} question(s). " + language_line + " "
        "Respond with ONLY a JSON object, no other text: "
        '{"questions": [{"question": "...", '
        '"options": {"A": "...", "B": "...", "C": "...", "D": "..."}, '
        '"correct": "A", "explanation": "one sentence on why this is correct"}]} '
        "Questions must be answerable from the given text alone. Exactly one option is "
        "correct; the other three should be plausible but clearly wrong once you know the "
        "answer. Keep each question and option under 25 words."
    )


def _generate_for_section(client, section_text, questions_per_section, language, max_chars=10000):
    from google.genai import types

    _quiz_limiter.wait_if_needed(weight=1)
    try:
        response = client.models.generate_content(
            model=_MODEL,
            contents=section_text[:max_chars],
            config=types.GenerateContentConfig(
                system_instruction=_system_prompt(questions_per_section, language),
                response_mime_type="application/json",
                max_output_tokens=800,
            ),
        )
    except Exception:  # noqa: BLE001
        return []  # one failed section shouldn't abort the whole quiz

    raw = (response.text or "").strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
        valid = []
        for q in data.get("questions", []):
            opts = q.get("options", {})
            if q.get("question") and len(opts) == 4 and q.get("correct") in opts:
                valid.append({
                    "question": str(q["question"])[:300],
                    "options": {k: str(v)[:200] for k, v in opts.items()},
                    "correct": q["correct"],
                    "explanation": str(q.get("explanation", ""))[:300],
                })
        return valid
    except (json.JSONDecodeError, ValueError):
        return []


def generate_quiz(client, pages, num_questions=10, language="en", progress_callback=None):
    """
    pages: list of {"page": int, "text": str} from pdf_reader.extract_pages()
    Returns a list of question dicts: {"question", "options": {A,B,C,D}, "correct", "explanation"}
    (may be slightly fewer than num_questions if some sections failed to parse).
    """
    num_sections = max(1, min(num_questions, 8))
    questions_per_section = max(1, -(-num_questions // num_sections))

    sections = _group_pages(pages, num_sections)
    if not sections:
        raise ValueError("No extractable text to build a quiz from.")

    total = len(sections)
    completed = 0
    lock = threading.Lock()
    results = [None] * total

    def worker(index, text):
        nonlocal completed
        results[index] = _generate_for_section(client, text, questions_per_section, language)
        with lock:
            completed += 1
            if progress_callback:
                progress_callback(completed, total)

    with ThreadPoolExecutor(max_workers=min(_MAX_CONCURRENT, total)) as executor:
        futures = [executor.submit(worker, i, s) for i, s in enumerate(sections)]
        for f in futures:
            f.result()

    all_questions = [q for section_qs in results if section_qs for q in section_qs]
    if not all_questions:
        raise ValueError("Couldn't generate any valid questions from this PDF.")
    return all_questions[:num_questions]

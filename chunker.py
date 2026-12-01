"""
chunker.py
----------
Splits extracted page text into overlapping chunks sized to roughly
CHUNK_TOKENS "AI tokens" each, with OVERLAP_TOKENS of overlap between
consecutive chunks so an answer that straddles a chunk boundary doesn't
get cut off. Each chunk keeps track of which page(s) it came from, so
answers can later cite real page numbers.

WHY THIS DOESN'T USE tiktoken FOR EXACT TOKEN COUNTING (an earlier
version did): tiktoken's built-in encodings are discovered through a
dynamic plugin mechanism (tiktoken_ext) that PyInstaller's static import
analysis can't see -- a packaged .exe fails with "Unknown encoding
cl100k_base. Plugins found: []" unless specific hidden-imports are added.
Worse: even with that fixed, tiktoken then needs to DOWNLOAD its ~1.7MB
encoding file from openaipublic.blob.core.windows.net the first time it's
used -- meaning a packaged app's very first PDF would silently need
internet access to a specific Microsoft-hosted URL just to count tokens,
with no obvious reason why if that request gets blocked on a restrictive
network (exactly the kind of thing to avoid right before a live demo).

None of that precision is actually necessary here: chunking only needs
"reasonably-sized, consistent pieces" for embedding, not an exact GPT
token count. A well-known rough estimate -- about 4 characters per token
for English text -- produces chunks close enough in size for retrieval to
work well, with zero network dependency and zero packaging fragility.
Chunk boundaries are then snapped to the nearest whitespace so words
aren't split mid-way.
"""

CHUNK_TOKENS = 600
OVERLAP_TOKENS = 80
_CHARS_PER_TOKEN = 4  # standard rough estimate for English text

CHUNK_CHARS = CHUNK_TOKENS * _CHARS_PER_TOKEN
OVERLAP_CHARS = OVERLAP_TOKENS * _CHARS_PER_TOKEN
_BOUNDARY_SEARCH = 60  # how far to look for a clean word break, in characters


def _snap_to_word_boundary(text, index):
    """Nudges `index` forward to the next whitespace, so a chunk doesn't
    end (or the next one start) in the middle of a word. Falls back to the
    original index if no whitespace is found within the search window."""
    limit = min(len(text), index + _BOUNDARY_SEARCH)
    for i in range(index, limit):
        if text[i].isspace():
            return i
    return index


def chunk_pages(pages, chunk_chars=CHUNK_CHARS, overlap_chars=OVERLAP_CHARS):
    """
    pages: list of {"page": int, "text": str} from pdf_reader.extract_pages()
    Returns: list of {"text": str, "pages": [int, ...]}
    """
    full_text = ""
    boundaries = []  # (char_start_offset_in_full_text, page_number)
    for p in pages:
        boundaries.append((len(full_text), p["page"]))
        full_text += p["text"] + " "

    if not full_text.strip():
        return []

    def pages_for_range(start, end):
        pages_in_range = set()
        for i, (offset, page_num) in enumerate(boundaries):
            next_offset = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(full_text)
            if offset < end and next_offset > start:
                pages_in_range.add(page_num)
        return sorted(pages_in_range)

    chunks = []
    start = 0
    n = len(full_text)
    step = max(1, chunk_chars - overlap_chars)

    while start < n:
        end = min(start + chunk_chars, n)
        if end < n:
            end = _snap_to_word_boundary(full_text, end)
        text = full_text[start:end].strip()
        if text:
            chunks.append({"text": text, "pages": pages_for_range(start, end)})
        if end >= n:
            break
        start += step

    return chunks

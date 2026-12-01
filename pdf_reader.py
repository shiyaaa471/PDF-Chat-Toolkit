"""
pdf_reader.py
-------------
Extracts text from a PDF, page by page, keeping each page's number attached
to its text so later answers can cite "page 42" instead of just a vague
"somewhere in the document".
"""

import re

import pymupdf as fitz


def extract_pages(pdf_path):
    """Returns a list of {"page": int (1-indexed), "text": str}, skipping
    pages with no extractable text (e.g. a blank divider page)."""
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(doc.page_count):
        text = doc[i].get_text()
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def is_scanned_pdf(pages, total_page_count):
    """Heuristic: if almost no text came out relative to the page count,
    this is very likely a scanned/image-only PDF (no OCR support here)."""
    if total_page_count == 0:
        return False
    extracted_chars = sum(len(p["text"]) for p in pages)
    avg_chars_per_page = extracted_chars / max(1, total_page_count)
    return avg_chars_per_page < 20

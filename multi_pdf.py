"""
multi_pdf.py
--------------
Extends chat to work across MULTIPLE open PDFs at once -- ask a question
that spans two or more documents, get an answer that draws from
whichever is actually relevant, with the source PDF named in citations
(not just a page number).

DELIBERATELY ADDITIVE, NOT A REWRITE: this does not change chunker.py,
embedder.py, vector_store.py, or chatpdf.py's single-PDF functions at
all -- those stay exactly as tested. This file calls them once per
document and combines the results into one VectorStore whose chunks are
additionally tagged with which PDF they came from, plus a parallel
answer function that cites sources by document name. The GUI decides
which path to use: single-PDF chat when only one PDF is open (unchanged
behavior), this module when more than one is open.
"""

from chunker import chunk_pages
from embedder import embed_texts, embed_query
from vector_store import VectorStore


def build_combined_index(client, docs, progress_callback=None):
    """
    docs: list of {"name": str, "pages": [{"page": int, "text": str}, ...]}
    Returns a VectorStore whose chunks additionally carry chunk["source"]
    set to that chunk's source document name.
    """
    all_chunks = []
    for doc in docs:
        doc_chunks = chunk_pages(doc["pages"])
        for c in doc_chunks:
            c["source"] = doc["name"]
        all_chunks.extend(doc_chunks)

    if not all_chunks:
        raise ValueError("No extractable text across the loaded PDFs.")

    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(client, texts, progress_callback=progress_callback)
    return VectorStore(all_chunks, embeddings)


def format_sources(results):
    """results: list of (chunk, score) from VectorStore.search(). Groups
    page numbers under each source document, e.g. 'unit3.pdf (p. 4, 5); unit4.pdf (p. 2)'."""
    by_doc = {}
    for chunk, _ in results:
        source = chunk.get("source", "document")
        by_doc.setdefault(source, set()).update(chunk.get("pages", []))
    parts = []
    for source, pages in by_doc.items():
        pages_str = ", ".join(str(p) for p in sorted(pages))
        parts.append(f"{source} (p. {pages_str})")
    return "; ".join(parts)


def answer_multi_question(client, store, question, history, last_sources):
    """Same shape as chatpdf.answer_question(), but the context is drawn
    from multiple documents and the system prompt asks Gemini to name
    which document a fact came from when it matters (e.g. comparisons)."""
    from google.genai import types
    import chatpdf  # reuse the same model/constants, not duplicate them

    query_vec = embed_query(client, question)
    results = store.search(query_vec, k=chatpdf.TOP_K)
    last_sources.clear()
    last_sources.extend(results)

    context_blocks = []
    for chunk, score in results:
        pages_label = ", ".join(str(p) for p in chunk["pages"])
        source = chunk.get("source", "document")
        context_blocks.append(f"[From: {source}, Pages {pages_label}]\n{chunk['text']}")
    context_text = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no relevant passages found)"

    doc_count = len({c.get("source", "document") for c, _ in results}) if results else 0
    user_turn = (f"Context excerpts from {doc_count} document(s):\n\n{context_text}\n\n"
                 f"Question: {question}")

    contents = list(history[-(chatpdf.MAX_HISTORY_TURNS * 2):])
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_turn)]))

    multi_doc_prompt = (
        chatpdf.SYSTEM_PROMPT +
        " You may be given excerpts from MULTIPLE documents at once -- when citing a fact, "
        "name which document it came from (not just the page number), especially when "
        "comparing or contrasting what different documents say."
    )

    response = client.models.generate_content(
        model=chatpdf.CHAT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=multi_doc_prompt, temperature=0.2),
    )
    answer = (response.text or "").strip()
    if not answer:
        answer = "(Gemini returned an empty response -- try rephrasing the question.)"

    history.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=answer)]))
    return answer

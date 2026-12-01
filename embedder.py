"""
embedder.py
-----------
Wraps Gemini's embeddings endpoint (gemini-embedding-001) -- Google's free
tier for this model (as of writing: 100 requests/min, 30,000 tokens/min,
1,000 requests/day; see https://ai.google.dev/gemini-api/docs/rate-limits).
No credit card needed, same API key you already used for DeckSpark.

Batches many chunks per request and rate-limits against the real 30,000
tokens/min budget using a sliding window (rate_limiter.py) -- it only
waits when actually approaching the limit, not on a flat fixed delay, so
small-to-medium PDFs (most of them) embed with little to no artificial
wait at all.

Uses task_type="RETRIEVAL_DOCUMENT" for the chunks being indexed and
task_type="RETRIEVAL_QUERY" for the user's question -- Gemini's embedding
model is trained asymmetrically for search, so using the matching
task_type for each side measurably improves retrieval quality versus
treating both the same way.
"""

import time

import numpy as np

from rate_limiter import SlidingWindowLimiter

EMBEDDING_MODEL = "gemini-embedding-001"

_BATCH_SIZE = 20
_MAX_RETRIES = 4

# 30,000 tokens/min is the real free-tier budget; a small safety margin
# (28,000) leaves room for estimation error, since chunk token counts here
# are approximated rather than measured exactly per-request.
_TOKENS_PER_CHUNK_ESTIMATE = 650  # chunks are built at ~600 tokens each (chunker.CHUNK_TOKENS)
_QUERY_TOKEN_ESTIMATE = 40        # a typical question is short
_embed_limiter = SlidingWindowLimiter(max_per_window=28000, window_seconds=60)


def embed_texts(client, texts, model=EMBEDDING_MODEL, progress_callback=None):
    """
    texts: list[str] -- the document chunks being indexed.
    Returns: np.ndarray of shape (len(texts), embedding_dim)
    progress_callback(done, total) is called after each batch.
    """
    if not texts:
        return np.zeros((0, 3072), dtype=np.float32)

    from google.genai import types

    all_vectors = []
    total = len(texts)

    for start in range(0, total, _BATCH_SIZE):
        batch = texts[start:start + _BATCH_SIZE]
        _embed_limiter.wait_if_needed(weight=len(batch) * _TOKENS_PER_CHUNK_ESTIMATE)
        vectors = _embed_with_retry(
            client, batch, model,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        all_vectors.extend(vectors)
        if progress_callback:
            progress_callback(min(start + _BATCH_SIZE, total), total)

    return np.array(all_vectors, dtype=np.float32)


def embed_query(client, text, model=EMBEDDING_MODEL):
    """Embeds a single string (the user's question) with the QUERY task
    type, matching it against DOCUMENT-embedded chunks for best retrieval."""
    from google.genai import types

    _embed_limiter.wait_if_needed(weight=_QUERY_TOKEN_ESTIMATE)
    vectors = _embed_with_retry(
        client, [text], model,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return np.array(vectors[0], dtype=np.float32)


def _embed_with_retry(client, batch, model, config):
    delay = 3.0
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.models.embed_content(model=model, contents=batch, config=config)
            return [e.values for e in response.embeddings]
        except Exception as exc:  # noqa: BLE001
            is_last = attempt == _MAX_RETRIES - 1
            if is_last:
                raise
            time.sleep(delay)
            delay *= 2

"""
vector_store.py
----------------
A small local vector index -- no server, no external vector DB. For the
size of a single PDF (typically a few hundred to a few thousand chunks)
brute-force cosine similarity in numpy is fast enough (milliseconds) and
keeps the dependency list short.

Also handles the on-disk cache: embeddings are the expensive/paid part of
this pipeline, so a given PDF is only ever embedded once. The cache key
factors in the file's size + modified time, so editing the PDF invalidates
the old cache automatically.
"""

import hashlib
import os
import pickle

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pdfchat_cache")


class VectorStore:
    def __init__(self, chunks, embeddings):
        self.chunks = chunks              # list of {"text": str, "pages": [int, ...]}
        self.embeddings = embeddings      # np.ndarray (n, dim), NOT yet normalized
        self._normed = self._normalize(embeddings)

    @staticmethod
    def _normalize(mat):
        if mat.size == 0:
            return mat
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        return mat / norms

    def search(self, query_vector, k=5):
        """Returns the top-k chunks as [(chunk_dict, similarity_score), ...],
        sorted by descending similarity (cosine similarity, range -1..1)."""
        if len(self.chunks) == 0:
            return []
        q = query_vector / (np.linalg.norm(query_vector) + 1e-8)
        scores = self._normed @ q
        k = min(k, len(self.chunks))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.chunks[i], float(scores[i])) for i in top_idx]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "embeddings": self.embeddings}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(data["chunks"], data["embeddings"])


def cache_path_for(pdf_path, chunk_tokens, overlap_tokens, embedding_model):
    os.makedirs(CACHE_DIR, exist_ok=True)
    stat = os.stat(pdf_path)
    key_raw = f"{os.path.abspath(pdf_path)}|{stat.st_size}|{stat.st_mtime}|{chunk_tokens}|{overlap_tokens}|{embedding_model}"
    key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join(CACHE_DIR, f"{base}_{key}.pkl")

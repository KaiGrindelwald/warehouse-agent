"""Embedders. All return L2-normalised float32 vectors, so inner product = cosine.

- HashingEmbedder: no model download, deterministic; unigrams and bigrams
  hashed into a fixed-size signed vector with sublinear term frequency. Used
  in tests and CI, and as a fallback.
- SentenceTransformerEmbedder: a real dense model (default BAAI/bge-small-en-v1.5).
"""
from __future__ import annotations

import hashlib
import logging
from typing import Protocol

import numpy as np

from .text import tokenize

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], *, query: bool = False) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 2048) -> None:
        self.dim, self.name = dim, f"hashing-{dim}"

    def _index(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def encode(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                j, sign = self._index(f)
                m[i, j] += sign * (1.0 + np.log(c))
        return _normalise(m)


class SentenceTransformerEmbedder:
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = model_name
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self._prefix = self.BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def encode(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        if query and self._prefix:
            texts = [self._prefix + t for t in texts]
        v = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


def get_embedder(name: str = "auto") -> Embedder:
    """'hashing', a sentence-transformers model name, or 'auto' (bge-small if installed)."""
    if name == "hashing":
        return HashingEmbedder()
    model = "BAAI/bge-small-en-v1.5" if name == "auto" else name
    try:
        return SentenceTransformerEmbedder(model)
    except Exception as e:  # missing package, no network, unknown model
        if name != "auto":
            raise
        log.warning("dense embedder unavailable (%s); falling back to hashing embedder", e)
        return HashingEmbedder()

"""Vector store: hnswlite (my HNSW library) when installed, exact numpy search otherwise.

The corpora here are small enough that exact search would do; the HNSW
backend is wired in so the same interface scales, and tests check that both
backends return the same neighbours.
"""
from __future__ import annotations

import threading

import numpy as np

try:
    import hnswlite  # pip install git+https://github.com/KaiGrindelwald/hnswlite
except ImportError:  # pragma: no cover - exercised when the extension is absent
    hnswlite = None


class VectorStore:
    def __init__(self, vectors: np.ndarray, backend: str = "auto", M: int = 16,
                 ef_construction: int = 200, ef_search: int = 64) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.n, self.dim = self.vectors.shape
        if backend == "auto":
            backend = "hnsw" if hnswlite is not None else "exact"
        if backend == "hnsw" and hnswlite is None:
            raise RuntimeError("hnswlite is not installed")
        self.backend = backend
        self.ef_search = ef_search
        # hnswlite searches share one visited table, so concurrent queries need a lock.
        self._lock = threading.Lock()
        if backend == "hnsw":
            self.index = hnswlite.Index(dim=self.dim, metric=hnswlite.Metric.InnerProduct,
                                        M=M, ef_construction=ef_construction)
            self.index.add_items(self.vectors)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k by cosine similarity. Returns (ids, similarities), best first."""
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        k = min(k, self.n)
        if self.backend == "hnsw":
            with self._lock:
                ids, dists = self.index.search(q, k=k, ef_search=max(self.ef_search, k))
            keep = ids[0] != np.iinfo(np.uint32).max
            return ids[0][keep].astype(np.int64), (1.0 - dists[0][keep])   # metric stores 1 - dot
        sims = self.vectors @ q[0]
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return top.astype(np.int64), sims[top]

"""Hybrid retrieval: BM25 (exact terms like 'P2', 'EMEA', '15%') + dense vectors
(paraphrases like 'how long can I send it back'), fused with reciprocal rank fusion.

RRF score(d) = sum over rankers r of 1 / (k + rank_r(d)), k = 60.
RRF needs no score calibration between the two rankers, which is why it is
the usual choice for combining lexical and dense results.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.catalog import CATALOG, FK_EDGES, TABLES, table_text
from .bm25 import BM25
from .embed import Embedder
from .text import Chunk, load_docs, tokenize
from .vector_store import VectorStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class Hit:
    chunk: Chunk
    score: float


class HybridIndex:
    """Generic hybrid index over a list of texts."""

    def __init__(self, texts: list[str], embedder: Embedder, backend: str = "auto", candidates: int = 20) -> None:
        self.embedder = embedder
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.store = VectorStore(embedder.encode(texts), backend=backend)
        self.candidates = candidates

    def rank(self, query: str, k: int, mode: str = "hybrid") -> list[tuple[int, float]]:
        n = self.candidates
        lexical = [int(i) for i in np.argsort(-self.bm25.scores(tokenize(query)))[:n]]
        ids, _ = self.store.search(self.embedder.encode([query], query=True)[0], n)
        dense = [int(i) for i in ids]
        if mode == "bm25":
            return [(i, 1.0) for i in lexical[:k]]
        if mode == "dense":
            return [(i, 1.0) for i in dense[:k]]
        return rrf([lexical, dense])[:k]


class DocIndex:
    def __init__(self, embedder: Embedder, docs_dir: str | Path = DOCS_DIR, backend: str = "auto") -> None:
        self.chunks = load_docs(docs_dir)
        self.index = HybridIndex([c.indexed_text for c in self.chunks], embedder, backend)

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        return [Hit(self.chunks[i], s) for i, s in self.index.rank(query, k, mode)]


class SchemaIndex:
    """Semantic search over table descriptions, then FK expansion so the
    retrieved tables can actually be joined."""

    def __init__(self, embedder: Embedder, backend: str = "auto") -> None:
        self.tables = list(CATALOG)
        # nine tables: exact search; HNSW is for the document corpus
        self.index = HybridIndex([table_text(t) for t in self.tables], embedder, "exact", candidates=len(self.tables))

    def search(self, query: str, k: int = 4, rules: str = "") -> list[str]:
        """Tables for `query`. `rules` = retrieved business-rule text: a question like
        "net revenue" only needs fact_returns because the metric definition says so, so
        the schema is searched with and without the rules and the results are unioned."""
        picked = [self.tables[i].name for i, _ in self.index.rank(query, k)]
        if rules:
            for i, _ in self.index.rank(f"{query}\n{rules}", k):
                if self.tables[i].name not in picked:
                    picked.append(self.tables[i].name)
        out = list(picked)
        facts = [t for t in picked if t.startswith("fact_")]
        for t in facts:
            # a returns/shipments/tickets question almost always needs the sales line it refers to
            for dep in sorted(FK_EDGES.get(t, ())):
                if dep == "fact_sales" and dep not in out:
                    out.append(dep)
        if any(t.startswith("fact_") for t in out) and "dim_date" not in out:
            out.append("dim_date")   # periods are always reported via dim_date (fiscal_calendar.md)
        return [t for t in out if t in TABLES]

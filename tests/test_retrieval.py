import numpy as np
import pytest

from warehouse_agent.eval.run import load_questions, retrieval_eval
from warehouse_agent.retrieval.bm25 import BM25
from warehouse_agent.retrieval.hybrid import DocIndex, SchemaIndex, rrf
from warehouse_agent.retrieval.text import chunk_markdown, tokenize
from warehouse_agent.retrieval.vector_store import VectorStore, hnswlite


def test_tokenize_stems_plurals():
    assert tokenize("Laptops categories P2 15% EMEA") == ["laptop", "category", "p2", "15%", "emea"]


def test_chunking_by_section():
    chunks = chunk_markdown("doc", "# Title\nintro\n## First part\nA\n## Second\nB")
    assert [c.chunk_id for c in chunks] == ["doc#intro", "doc#first-part", "doc#second"]
    assert chunks[1].indexed_text.startswith("Title - First part")


def test_bm25_prefers_rare_matching_terms():
    bm = BM25([tokenize("refund window policy"), tokenize("delivery window carrier"), tokenize("refund refund fee")])
    assert int(np.argmax(bm.scores(tokenize("refund fee")))) == 2


def test_rrf_rewards_agreement():
    fused = dict(rrf([[1, 2, 3], [2, 1, 4]]))
    assert fused[1] == fused[2] > fused[3]


@pytest.mark.skipif(hnswlite is None, reason="hnswlite not installed")
def test_hnsw_and_exact_agree(embedder):
    rng = np.random.default_rng(0)
    v = rng.standard_normal((500, 64)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    exact, approx = VectorStore(v, "exact"), VectorStore(v, "hnsw", ef_search=200)
    agree = np.mean([len(set(exact.search(v[i], 10)[0]) & set(approx.search(v[i], 10)[0])) / 10 for i in range(50)])
    assert agree > 0.95


def test_doc_retrieval_quality(embedder):
    r = retrieval_eval(load_questions(), embedder, "auto")
    assert r["docs"]["hybrid"]["recall@3"] >= 0.9
    assert r["schema"]["recall"] >= 0.9


def test_rules_aware_schema_search(embedder):
    docs, schema = DocIndex(embedder), SchemaIndex(embedder)
    q = "What was net revenue in FY2026 Q1?"
    rules = "\n".join(h.chunk.text for h in docs.search(q, 2))
    assert "fact_returns" in schema.search(q, 4, rules)      # refunds come from the metric definition

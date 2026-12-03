"""The vector store: the setting, the in-memory and ChromaDB stores, staleness,
fallback and the search line on the health endpoint. Synthetic vectors only."""

from __future__ import annotations

import random
import socket

import pytest
from fastapi.testclient import TestClient

from conftest import PASSAGES as APP_PASSAGES
from dalil import retrieve as r
from dalil import vectors as v
from test_retrieve import PASSAGES, LetterEmbedder

needs_chroma = pytest.mark.skipif(not v.chroma_installed(), reason="chromadb not installed (uv sync --extra itu)")


def rand_vectors(n: int, dim: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


# --- the setting ----------------------------------------------------------------


def test_mode_defaults_to_auto_and_rejects_unknown_values():
    assert v.mode({}) == "auto"
    assert v.mode({v.ENV: " Memory "}) == "memory"
    with pytest.raises(v.VectorStoreError):
        v.mode({v.ENV: "faiss"})


def test_auto_uses_chroma_only_when_installed(monkeypatch):
    monkeypatch.setattr(v, "chroma_installed", lambda: False)
    assert v.resolve({}) == "memory"
    assert v.resolve({v.ENV: "memory"}) == "memory"
    with pytest.raises(v.VectorStoreError, match="not installed"):
        v.resolve({v.ENV: "chroma"})
    monkeypatch.setattr(v, "chroma_installed", lambda: True)
    assert v.resolve({}) == "chroma"
    assert v.resolve({v.ENV: "memory"}) == "memory"


def test_make_retriever_fails_loudly_for_chroma_without_the_package(monkeypatch, tmp_path):
    path = tmp_path / "passages.jsonl"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr(v, "chroma_installed", lambda: False)
    monkeypatch.setenv(v.ENV, "chroma")
    with pytest.raises(v.VectorStoreError):
        r.make_retriever(path)
    monkeypatch.setenv(v.ENV, "auto")
    assert r.make_retriever(path).store == "memory"


def test_store_dir_is_named_after_the_passages_file(tmp_path):
    assert v.store_dir(v.REPO_ROOT / "build" / "passages.jsonl", {}) == v.DEFAULT_ROOT / "build-passages"
    assert v.store_dir(v.REPO_ROOT / "kb" / "uk" / "index" / "passages.jsonl", {v.ENV_DIR: str(tmp_path)}) == \
        tmp_path / "kb-uk-index-passages"
    outside = v.store_dir(tmp_path / "p.jsonl", {})
    assert outside.parent == v.DEFAULT_ROOT and outside.name.startswith("path-")


def test_signature_changes_with_any_id_text_or_model():
    base = v.signature(["a", "b"], ["one", "two"], "m", "passage: ")
    assert base == v.signature(["a", "b"], ["one", "two"], "m", "passage: ")
    assert base != v.signature(["a", "b"], ["one", "two!"], "m", "passage: ")
    assert base != v.signature(["a", "c"], ["one", "two"], "m", "passage: ")
    assert base != v.signature(["a", "b"], ["one", "two"], "other", "passage: ")
    assert base != v.signature(["a"], ["one"], "m", "passage: ")


# --- memory store: today's search ------------------------------------------------


def test_memory_store_is_the_old_exact_search():
    vecs = rand_vectors(40, 6, 1)
    q = r._unit(rand_vectors(1, 6, 2)[0])
    mem = v.MemoryVectors(vecs)
    units = [r._unit(x) for x in vecs]
    expected = r._top({i: sum(a * b for a, b in zip(q, u)) for i, u in enumerate(units)}.items(), 10)
    assert mem.top(q, 10) == expected
    assert mem.scores(q, [3, 7]) == {3: expected_score(q, units[3]), 7: expected_score(q, units[7])}


def expected_score(q, u):
    return sum(a * b for a, b in zip(q, u))


def test_hybrid_in_memory_matches_the_old_code_exactly():
    """The memory store gives the hits, scores and dense values the code on main gave."""
    emb = LetterEmbedder()
    hyb = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory")
    lex = r.Retriever(PASSAGES)
    vectors = [r._unit(x) for x in emb.embed([r.Retriever.index_text(p) for p in PASSAGES])]
    for query in ("gratuity", "visa renewal", "notice period"):
        bm25 = lex.scores(query)
        qvec = r._unit(emb.embed([query])[0])
        cosine = {i: sum(a * b for a, b in zip(qvec, x)) for i, x in enumerate(vectors)}
        fused: dict[int, float] = {}
        for ranking in (r._top(bm25.items(), 50), r._top(cosine.items(), 50)):
            for rank, (i, _) in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        old = [lex.hit(i, bm25.get(i, 0.0), cosine[i]) for i, _ in r._top(fused.items(), 4)]
        assert hyb.search(query, 4) == old
    assert hyb.last_search["store"] == "memory"
    assert set(hyb.last_search) == {"store", "embed_ms", "keyword_ms", "vector_ms", "fusion_ms", "ms"}


# --- ChromaDB store ----------------------------------------------------------------


@needs_chroma
def test_chroma_top_equals_exact_top(tmp_path):
    vecs = rand_vectors(600, 48, 3)
    ids = [f"p{i}" for i in range(len(vecs))]
    mem = v.MemoryVectors(vecs)
    store = v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs)
    assert store.rebuilt and len(store) == 600
    for q in rand_vectors(40, 48, 4):
        q = r._unit(q)
        exact = mem.top(q, 50)
        got = store.top(q, 50)
        assert [i for i, _ in got] == [i for i, _ in exact]
        assert [s for _, s in got] == pytest.approx([s for _, s in exact], abs=1e-6)
        assert [i for i, _ in store.candidates(q, 50)] == [i for i, _ in exact]
        assert store.scores(q, [5, 9]) == pytest.approx(mem.scores(q, [5, 9]), abs=1e-6)


@needs_chroma
def test_chroma_keeps_duplicate_vectors_in_passage_order(tmp_path):
    vecs = rand_vectors(30, 8, 5)
    vecs[20] = list(vecs[3])  # the same text twice gives the same vector
    store = v.ChromaVectors(tmp_path / "s", [f"p{i}" for i in range(30)], "sig", lambda: vecs)
    top = [i for i, _ in store.top(r._unit(vecs[3]), 2)]
    assert top == [3, 20]


@needs_chroma
def test_chroma_store_is_reused_when_fresh_and_rebuilt_when_stale(tmp_path):
    vecs = rand_vectors(50, 8, 6)
    ids = [f"p{i}" for i in range(50)]
    calls = []

    def vectors():
        calls.append(1)
        return vecs

    assert v.ChromaVectors(tmp_path / "s", ids, "sig-1", vectors).rebuilt
    again = v.ChromaVectors(tmp_path / "s", ids, "sig-1", vectors)
    assert not again.rebuilt and len(calls) == 1  # no vectors needed to open a fresh store
    changed = v.ChromaVectors(tmp_path / "s", ids, "sig-2", vectors)
    assert changed.rebuilt and len(calls) == 2
    fewer = v.ChromaVectors(tmp_path / "s", ids[:40], "sig-2", lambda: vecs[:40])
    assert fewer.rebuilt and fewer._col.count() == 40


@needs_chroma
def test_a_build_cut_short_is_seen_as_stale(tmp_path):
    vecs = rand_vectors(20, 8, 7)
    ids = [f"p{i}" for i in range(20)]
    store = v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs)
    store._col.modify(metadata={"dalil_signature": "building", "dalil_count": -1})
    assert v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs).rebuilt


@needs_chroma
def test_chroma_store_registers_no_embedding_function(tmp_path):
    vecs = rand_vectors(10, 8, 8)
    store = v.ChromaVectors(tmp_path / "s", [f"p{i}" for i in range(10)], "sig", lambda: vecs)
    assert store._col.configuration.get("embedding_function") is None
    assert store._col.configuration["hnsw"]["space"] == "cosine"
    assert store._col.configuration["hnsw"]["ef_search"] >= v.EF_SEARCH


@needs_chroma
def test_chroma_store_never_opens_a_network_connection(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network connection attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    vecs = rand_vectors(30, 8, 9)
    store = v.ChromaVectors(tmp_path / "net", [f"p{i}" for i in range(30)], "sig", lambda: vecs)
    assert len(store.top(r._unit(vecs[0]), 5)) == 5


@needs_chroma
def test_hybrid_with_chroma_matches_hybrid_in_memory(tmp_path):
    emb = LetterEmbedder()
    mem = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory")
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    for query in ("gratuity", "visa renewal", "notice period", "zzz"):
        a, b = mem.search(query, 6), chroma.search(query, 6)
        assert [h.passage_id for h in a] == [h.passage_id for h in b]
        assert [h.score for h in a] == [h.score for h in b]
        assert [h.dense for h in a] == pytest.approx([h.dense for h in b], abs=1e-6)
    assert chroma.last_search["store"] == "chroma"
    status = chroma.search_status()
    assert status["store"] == "chroma" and status["vectors"] == len(PASSAGES)
    assert status["label"] == f"Search: keywords and vector database (ChromaDB), {len(PASSAGES)} vectors"


@needs_chroma
def test_a_failing_store_falls_back_to_memory_without_failing_the_question(tmp_path):
    emb = LetterEmbedder()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    expected = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory").search("gratuity", 4)

    def broken(*args, **kwargs):
        raise RuntimeError("collection gone")

    chroma.vector_index().top = broken
    hits = chroma.search("gratuity", 4)
    assert [h.passage_id for h in hits] == [h.passage_id for h in expected]
    assert chroma.last_search["store"] == "memory" and chroma.store_failures == 1
    status = chroma.search_status()
    assert status["store"] == "memory" and "failed" in status["label"] and "collection gone" in status["error"]


def test_search_status_without_an_embedder_or_in_memory():
    assert r.HybridRetriever(r.Retriever(PASSAGES)).search_status() == {
        "store": "keywords", "vectors": 0, "label": "Search: keywords only"}
    hyb = r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder())
    assert hyb.search_status()["label"] == f"Search: keywords and vectors in memory, {len(PASSAGES)} vectors"


def test_store_argument_is_checked():
    with pytest.raises(ValueError):
        r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder(), store="faiss")
    with pytest.raises(ValueError):
        r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder(), store="chroma")


# --- health endpoint and audit trail --------------------------------------------------


def test_health_names_the_search_and_the_audit_records_the_store(tmp_path, passages):
    from dalil.app import create_app
    from dalil.pipeline import Pipeline
    from dalil.store import Store

    hyb = r.HybridRetriever(r.Retriever(APP_PASSAGES), LetterEmbedder())
    pipeline = Pipeline(Store(tmp_path / "dalil.db"), hyb, passages, zetaris_factory=None, rules=())
    client = TestClient(create_app(pipeline, web_dir=None), base_url="http://127.0.0.1")
    health = client.get("/api/health").json()
    assert health["search"]["label"] == f"Search: keywords and vectors in memory, {len(APP_PASSAGES)} vectors"
    qid = client.post("/api/questions", json={"question": "How early can I renew the resident card?"}).json()["id"]
    retrieved = [a for a in client.get(f"/api/questions/{qid}").json()["audit"] if a["kind"] == "retrieved"]
    assert retrieved[0]["detail"]["store"] == "memory"
    assert isinstance(retrieved[0]["detail"]["search_ms"], float)


# --- review fixes: store errors that look like OSError, unreadable collections ---------


@needs_chroma
def test_a_disk_error_opening_the_store_falls_back_to_memory_not_keywords(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("read-only build folder")

    monkeypatch.setattr(v, "_client", denied)
    emb = LetterEmbedder()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    expected = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory").search("gratuity", 4)
    assert chroma.search("gratuity", 4) == expected
    assert chroma.last_search["store"] == "memory" and chroma.dense_failures == 0
    assert "PermissionError" in chroma.search_status()["error"]


@needs_chroma
def test_store_failure_with_the_embedder_down_answers_with_keywords(tmp_path):
    class Flaky(LetterEmbedder):
        down = False

        def embed(self, texts):
            if self.down and len(texts) > 1:
                raise ConnectionRefusedError("embedding server down")
            return super().embed(texts)

    emb = Flaky()
    r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s").search("visa", 2)
    # A fresh process opens the built store without loading the passage vectors.
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    chroma.vector_index()
    emb.down = True

    def broken(*args, **kwargs):
        raise RuntimeError("collection gone")

    chroma.vector_index().top = broken
    hits = chroma.search("gratuity", 2)
    assert [h.passage_id for h in hits] == [h.passage_id for h in r.Retriever(PASSAGES).search("gratuity", 2)]
    assert chroma.last_search["store"] == "keywords" and chroma.store_failures == 0


@needs_chroma
def test_an_unreadable_collection_is_rebuilt(tmp_path, monkeypatch):
    vecs = rand_vectors(20, 8, 10)
    ids = [f"p{i}" for i in range(20)]
    v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs)
    client = v._client(tmp_path / "s")
    real = client.get_collection
    calls = []

    def unreadable(*args, **kwargs):
        if not calls:
            calls.append(1)
            raise ValueError("configuration cannot be parsed")
        return real(*args, **kwargs)

    monkeypatch.setattr(client, "get_collection", unreadable)
    store = v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs)
    assert store.rebuilt and store._col.count() == 20


def test_memory_store_keeps_unit_vectors_as_given():
    vecs = [r._unit(x) for x in rand_vectors(5, 4, 11)]
    assert v.MemoryVectors(vecs, normalised=True)._vectors == vecs

"""The vector store: the setting, the in-memory and ChromaDB stores, staleness,
fallback and the search line on the health endpoint. Synthetic vectors only."""

from __future__ import annotations

import random
import socket
from pathlib import Path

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


def break_collection(store, monkeypatch):
    """Make every call on the collection fail, and reopening it too."""
    def broken(*args, **kwargs):
        raise RuntimeError("collection gone")

    monkeypatch.setattr(store._col, "query", broken)
    monkeypatch.setattr(store._col, "get", broken)
    monkeypatch.setattr(store, "_open", broken)


@needs_chroma
def test_a_store_that_stays_broken_falls_back_to_memory_without_failing_the_question(tmp_path, monkeypatch):
    emb = LetterEmbedder()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    expected = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory").search("gratuity", 4)
    break_collection(chroma.vector_index(), monkeypatch)
    hits = chroma.search("gratuity", 4)
    assert [h.passage_id for h in hits] == [h.passage_id for h in expected]
    assert chroma.last_search["store"] == "memory" and chroma.store_failures == 1
    status = chroma.search_status()
    assert status["store"] == "memory" and "failed" in status["label"] and "collection gone" in status["error"]


def test_search_status_without_an_embedder_or_in_memory():
    assert r.HybridRetriever(r.Retriever(PASSAGES)).search_status() == {
        "store": "keywords", "vectors": 0, "label": "Search: keywords only"}
    hyb = r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder())
    hyb.search("visa", 1)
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
    assert client.get("/api/health").json()["search"]["label"] == "Search: vector store not opened yet"
    qid = client.post("/api/questions", json={"question": "How early can I renew the resident card?"}).json()["id"]
    health = client.get("/api/health").json()
    assert health["search"]["label"] == f"Search: keywords and vectors in memory, {len(APP_PASSAGES)} vectors"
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
def test_falling_back_needs_no_embedder(tmp_path, monkeypatch):
    class Flaky(LetterEmbedder):
        down = False

        def embed(self, texts):
            if self.down and len(texts) > 1:
                raise ConnectionRefusedError("embedding server down")
            return super().embed(texts)

    emb = Flaky()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    break_collection(chroma.vector_index(), monkeypatch)
    emb.down = True  # passage embeddings unreachable; the question's own still works
    hits = chroma.search("gratuity", 2)
    assert chroma.last_search["store"] == "memory" and len(hits) == 2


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


# --- review round 2 --------------------------------------------------------------------


def test_last_search_is_kept_per_thread():
    import threading

    hyb = r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder())
    hyb.search("gratuity", 2)
    mine = dict(hyb.last_search)
    other: dict = {}

    def elsewhere():
        hyb.last_search = {"store": "keywords", "ms": 1.0}
        other.update(hyb.last_search)

    t = threading.Thread(target=elsewhere)
    t.start()
    t.join()
    assert hyb.last_search == mine and other["store"] == "keywords"


def test_the_audit_records_every_search_of_a_question(tmp_path, passages):
    from dalil.pipeline import Pipeline
    from dalil.store import Store

    hyb = r.HybridRetriever(r.Retriever(APP_PASSAGES), LetterEmbedder())
    pipeline = Pipeline(Store(tmp_path / "dalil.db"), hyb, passages, zetaris_factory=None, rules=())
    searches: list = []
    pipeline.search("renew the resident card", set(), english="renew the resident card", searches=searches)
    assert [x["store"] for x in searches] == ["memory", "memory"]


@needs_chroma
def test_an_embedder_error_is_not_a_store_failure(tmp_path):
    class Wrong(LetterEmbedder):
        def embed(self, texts):
            if len(texts) > 1:
                raise ValueError("wrong reply")
            return super().embed(texts)

    chroma = r.HybridRetriever(r.Retriever(PASSAGES), Wrong(), store="chroma", store_dir=tmp_path / "s")
    with pytest.raises(ValueError):
        chroma.search("gratuity", 2)
    assert chroma.store_failures == 0 and chroma._index is None


@needs_chroma
def test_one_failed_call_reopens_the_collection_and_stays_on_chroma(tmp_path, monkeypatch):
    emb = LetterEmbedder()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    store = chroma.vector_index()
    real = store._col.query
    calls = []

    def once(*args, **kwargs):
        if not calls:
            calls.append(1)
            raise RuntimeError("collection was rebuilt by another process")
        return real(*args, **kwargs)

    monkeypatch.setattr(store._col, "query", once)
    hits = chroma.search("gratuity", 3)
    assert len(hits) == 3 and chroma.last_search["store"] == "chroma" and chroma.store_failures == 0


@needs_chroma
def test_a_collection_with_other_vectors_is_stale_and_a_wrong_width_is_refused(tmp_path):
    ids = [f"p{i}" for i in range(20)]
    first, second = rand_vectors(20, 8, 12), rand_vectors(20, 8, 13)
    texts = ["same text"] * 20
    sig = lambda vecs: v.signature(ids, texts, "m", "p", *v.vector_digest([r._unit(x) for x in vecs]))
    assert sig(first) != sig(second)
    assert v.ChromaVectors(tmp_path / "s", ids, sig(first), lambda: first).rebuilt
    store = v.ChromaVectors(tmp_path / "s", ids, sig(second), lambda: second)
    assert store.rebuilt and store.width == 8
    assert not v.ChromaVectors(tmp_path / "s", ids, sig(second), lambda: second).rebuilt
    with pytest.raises(ValueError, match="wide"):
        store.top([1.0] * 9, 5)


@needs_chroma
def test_two_builders_of_one_folder_take_turns(tmp_path):
    import threading

    vecs = rand_vectors(200, 16, 14)
    ids = [f"p{i}" for i in range(200)]
    built: list = []
    errors: list = []

    def build():
        try:
            built.append(v.ChromaVectors(tmp_path / "s", ids, "sig", lambda: vecs).rebuilt)
        except Exception as e:  # pragma: no cover - the failure being guarded against
            errors.append(e)

    threads = [threading.Thread(target=build) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and sorted(built) == [False, False, True]


def test_measure_search_uses_its_own_folder_by_default():
    text = (Path(__file__).resolve().parent.parent / "scripts" / "measure_search.py").read_text("utf-8")
    assert 'tempfile.mkdtemp(prefix="dalil-measure-")' in text and "vstore.store_dir(" not in text


def test_health_says_when_the_store_is_not_open_or_search_fell_to_keywords():
    class Down(LetterEmbedder):
        def embed(self, texts):
            raise ConnectionRefusedError("down")

    hyb = r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder())
    assert hyb.search_status()["label"] == "Search: vector store not opened yet"
    down = r.HybridRetriever(r.Retriever(PASSAGES), Down())
    down.search("gratuity", 2)
    assert down.search_status()["store"] == "keywords" and "did not answer" in down.search_status()["label"]


# --- review round 3: no question fails or waits because of the vector store ------------


@needs_chroma
def test_an_unknown_id_or_missing_rows_from_the_store_fall_back_to_memory(tmp_path, monkeypatch):
    emb = LetterEmbedder()
    expected = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="memory").search("gratuity", len(PASSAGES))
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "a")
    store = chroma.vector_index()
    real = store._col.query

    def foreign(*args, **kwargs):
        out = real(*args, **kwargs)
        out["ids"][0][0] = "not-a-passage"
        return out

    monkeypatch.setattr(store._col, "query", foreign)
    assert [h.passage_id for h in chroma.search("gratuity", len(PASSAGES))] == [h.passage_id for h in expected]
    assert chroma.last_search["store"] == "memory"

    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "b")
    store = chroma.vector_index()
    real_get = store._col.get
    monkeypatch.setattr(store._col, "get", lambda *a, **k: {"ids": [], "embeddings": []})
    monkeypatch.setattr(store, "top", lambda q, n: [(0, 0.5)])  # leaves the other hits to be filled in
    hits = chroma.search("gratuity", 3)
    assert hits and chroma.last_search["store"] == "memory" and chroma.store_failures == 1
    assert real_get  # the real get was replaced only for this store


@needs_chroma
def test_a_question_vector_of_another_width_is_answered_from_keywords(tmp_path, passages):
    from dalil.pipeline import Pipeline
    from dalil.store import Store

    class Wider(LetterEmbedder):
        def embed_query(self, text):
            return [1.0] * 9

    for store, folder in (("chroma", tmp_path / "s"), ("memory", None)):
        hyb = r.HybridRetriever(r.Retriever(APP_PASSAGES), Wider(), store=store, store_dir=folder)
        hits = hyb.search("renew the resident card", 2)
        assert [h.passage_id for h in hits] == [h.passage_id for h in r.Retriever(APP_PASSAGES).search(
            "renew the resident card", 2)]
        assert hyb.last_search["store"] == "keywords" and "wide" in hyb.last_search["reason"]
        assert hyb.store_failures == 0
    pipeline = Pipeline(Store(tmp_path / "dalil.db"), hyb, passages, zetaris_factory=None, rules=())
    searches: list = []
    pipeline.search("renew the resident card", set(), searches=searches)
    assert searches[0]["store"] == "keywords" and "wide" in searches[0]["reason"]


@needs_chroma
def test_a_held_build_lock_is_waited_on_briefly_then_search_uses_memory(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(v, "LOCK_WAIT", 0.2)
    folder = tmp_path / "s"
    folder.mkdir()
    with open(folder / ".dalil-build.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # another process building
        chroma = r.HybridRetriever(r.Retriever(PASSAGES), LetterEmbedder(), store="chroma", store_dir=folder)
        hits = chroma.search("gratuity", 2)
        fcntl.flock(held, fcntl.LOCK_UN)
    assert len(hits) == 2 and chroma.last_search["store"] == "memory"
    assert "another process" in chroma.search_status()["error"]


@needs_chroma
def test_a_collection_rebuilt_by_another_process_is_not_rebuilt_back(tmp_path, monkeypatch):
    emb = LetterEmbedder()
    chroma = r.HybridRetriever(r.Retriever(PASSAGES), emb, store="chroma", store_dir=tmp_path / "s")
    store = chroma.vector_index()
    # Another process with other passages for the same file rebuilt the collection.
    other = v.ChromaVectors(tmp_path / "s", [f"x{i}" for i in range(4)], "other-build",
                            lambda: rand_vectors(4, 6, 15))
    assert other.rebuilt
    calls = []
    real = store._col.query

    def gone(*args, **kwargs):
        if not calls:
            calls.append(1)
            raise RuntimeError("collection was replaced")
        return real(*args, **kwargs)

    monkeypatch.setattr(store._col, "query", gone)
    hits = chroma.search("gratuity", 2)
    assert len(hits) == 2 and chroma.last_search["store"] == "memory"
    meta = v._client(tmp_path / "s").get_collection(v.COLLECTION, embedding_function=None).metadata
    assert meta["dalil_signature"] == "other-build"  # left as the other process built it


def test_auto_is_memory_on_a_host_without_file_locks(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "fcntl" else real(name, *a))
    assert not v.chroma_installed() and v.resolve({}) == "memory"

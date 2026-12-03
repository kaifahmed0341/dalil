"""The knowledge base keeps itself current: sources named in the profile,
the updater, the vector store following by passage id, the swap in the
running app, old answers keeping their text, and new_kb.py. Synthetic
documents only."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import random
import shutil
import socket
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dalil import kb, retrieve as r, vectors as v
from dalil.corpus import doc_kind, extract_document
from dalil.updates import Updater, fetch_url, scan_folder, watch_seconds
from test_retrieve import LetterEmbedder

ROOT = Path(__file__).resolve().parent.parent
needs_chroma = pytest.mark.skipif(not v.chroma_installed(), reason="chromadb not installed (uv sync --extra itu)")

LEAVE = """# Annual leave policy

Full-time employees get 25 working days of paid annual leave each calendar year.

Book leave through the HR portal at least two weeks before the first day you want off.
"""
NOTICE = """# Notice periods policy

After probation, an employee who resigns must give 4 weeks' written notice to their line manager.
"""


class HashEmbedder:
    """Deterministic vectors from a text's hash: distinct texts, distinct vectors."""

    model = "hash-test"

    def embed(self, texts):
        out = []
        for t in texts:
            rng = random.Random(hashlib.sha256(t.encode("utf-8")).digest())
            out.append([rng.gauss(0, 1) for _ in range(24)])
        return out


@pytest.fixture(autouse=True)
def no_dalil_settings(monkeypatch):
    """These tests set what they need; the shell's DALIL_ settings (a stage kit's
    reuse, watching, model servers) never leak in."""
    import os

    for key in [k for k in os.environ if k.startswith("DALIL_")]:
        monkeypatch.delenv(key, raising=False)


def write(folder: Path, files: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")


def make_profile(tmp_path: Path, folder: Path | None, urls: tuple[str, ...] = (), kb_id: str = "hr-test"):
    built = tmp_path / "built"
    return kb.Profile(id=kb_id, name="HR test", country="Example", audience="staff",
                      manifest=built / "MANIFEST.csv", documents=built / "documents.jsonl",
                      passages=built / "passages.jsonl", corpus_dir=built / "files", store=built / "dalil.db",
                      open_data_dir=None, open_data_rules=False, review_memory=False,
                      sources=kb.Sources(folder, urls, None))


def passages_of(profile) -> list[dict]:
    return [json.loads(line) for line in Path(profile.passages).read_text("utf-8").splitlines()]


# --- reading .txt and .md -----------------------------------------------------------------


def test_text_and_markdown_files_are_extracted_with_exact_positions(tmp_path):
    from dalil.chunk import chunk_document, verify_passage

    write(tmp_path, {"leave.md": LEAVE, "notes.txt": "Line one.\r\n\r\nLine   two.\n"})
    assert doc_kind("leave.md") == doc_kind("notes.txt") == "text"
    for name in ("leave.md", "notes.txt"):
        row = {"file": name, "title": name, "publisher": "", "source_url": "", "retrieved_utc": "",
               "sha256": "", "language": "en", "topic": "", "licence_note": ""}
        doc = extract_document(row, tmp_path)
        assert doc["kind"] == "text" and doc["pages"][0]["page"] == 1
        page = doc["pages"][0]["text"]
        passages = chunk_document(doc)
        assert passages and all(verify_passage(p, page) for p in passages)
    assert "Line two." in extract_document({**row, "file": "notes.txt"}, tmp_path)["pages"][0]["text"]


# --- profiles name their sources ------------------------------------------------------------


def test_a_profile_names_its_sources_and_defaults_its_files():
    p = kb.load("hr-sample")
    assert p.sources.folder == ROOT / "kb" / "hr-sample" / "policies"
    assert p.sources.check_every_seconds == 5 and p.sources.urls == ()
    assert p.passages == ROOT / "build" / "kb" / "hr-sample" / "passages.jsonl"
    assert p.build_dir == ROOT / "build" / "kb" / "hr-sample"
    assert "sample documents written for the dalil demo" in p.description.lower()
    assert "(sample)" in p.name
    assert kb.load("uae").sources is None and kb.load("uk").sources is None


@pytest.mark.parametrize("sources, message", [
    ({}, "needs a folder"),
    ({"urls": ["ftp://x"]}, "not a web address"),
    ({"folder": "kb/x", "check_every_minutes": 0}, "positive"),
    ("kb/x", "sources must be"),
])
def test_bad_sources_are_refused(sources, message):
    with pytest.raises(kb.ProfileError, match=message):
        kb.parse({"id": "x", "name": "X", "country": "X", "audience": "x", "sources": sources})


def test_watching_is_off_by_default():
    assert watch_seconds({}) == 0 and watch_seconds({"DALIL_KB_WATCH_SECONDS": "30"}) == 30
    assert watch_seconds({"DALIL_KB_WATCH_SECONDS": "soon"}) == 0


# --- the updater ------------------------------------------------------------------------------


def test_first_build_then_one_changed_document(tmp_path):
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE, ".hidden.md": "x", "image.png": "x"})
    profile = make_profile(tmp_path, folder)
    u = Updater(profile)
    first = u.check("first build")
    assert first.applied and {d["doc_id"]: d["change"] for d in first.entry["documents"]} == {
        "annual-leave": "added", "notice": "added"}
    assert u.check("again").entry["status"] == "no_change"
    old_sha = hashlib.sha256(LEAVE.encode()).hexdigest()
    write(folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days")})
    second = u.check("background check")
    [d] = second.entry["documents"]
    assert d["doc_id"] == "annual-leave" and d["change"] == "changed" and d["old_sha"] == old_sha
    assert d["passages_removed"] == d["passages_added"] >= 1
    assert any("30 working days" in p["text"] for p in passages_of(profile))
    assert not any("25 working days" in p["text"] for p in passages_of(profile))
    # Both versions kept; the notice policy untouched.
    assert "25 working days" in json.dumps(u.version("annual-leave", old_sha))
    assert u.version("annual-leave", d["new_sha"]) is not None
    log = u.log()
    assert [e["trigger"] for e in log] == ["background check", "first build"]  # no-change checks are not logged
    assert u.state()["last_check"] >= u.state()["last_change"]
    docs = {x["doc_id"]: x for x in u.documents()}
    assert docs["annual-leave"]["sha256"] == d["new_sha"]


def test_removed_document_and_suspicious_updates(tmp_path):
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder)
    u = Updater(profile)
    u.check("first build")
    before = passages_of(profile)
    # Under half the previous length: held, the old version stays.
    write(folder, {"annual-leave.md": "# Annual leave\n\nAsk HR.\n"})
    held = u.check("background check")
    assert not held.applied and held.entry["status"] == "held"
    assert "under half" in held.entry["documents"][0]["reason"]
    assert passages_of(profile) == before
    # No text at all: held.
    write(folder, {"annual-leave.md": "   \n"})
    assert "no text" in u.check("background check").entry["documents"][0]["reason"]
    # The same hold again is not logged twice.
    n = len(u.log(100))
    u.check("background check")
    assert len(u.log(100)) == n
    # A removed file is removed, with its passages.
    write(folder, {"annual-leave.md": LEAVE})
    (folder / "notice.md").unlink()
    gone = u.check("background check")
    assert {d["doc_id"]: d["change"] for d in gone.entry["documents"]} == {"notice": "removed"}
    assert not any(p["doc_id"] == "notice" for p in passages_of(profile))
    # Every document gone at once looks like a missing folder: held.
    (folder / "annual-leave.md").unlink()
    everything = u.check("background check")
    assert not everything.applied and "every document" in everything.entry["documents"][0]["reason"]
    assert passages_of(profile)


# --- web addresses ------------------------------------------------------------------------------


@pytest.fixture
def local_site(tmp_path):
    pages = {"/leave": (200, "text/html", f"<html><head><title>Leave</title></head><body><p>{LEAVE}</p></body></html>"),
             "/gone": (404, "text/html", "missing")}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            status, ctype, body = pages.get(self.path, (404, "text/plain", "no"))
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = None
    for port in range(29050, 29100):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    assert server is not None
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", pages
    server.shutdown()


def free_port() -> int:
    for port in range(29000, 29050):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


def test_web_addresses_are_read_and_problems_are_recorded_not_raised(tmp_path, local_site):
    base, pages = local_site
    dead = f"http://127.0.0.1:{free_port()}/nothing-listens-here"
    doc = fetch_url(f"{base}/leave", timeout=5)
    assert doc.data and doc.title == "Leave" and doc.file.endswith(".html")
    assert "404" in fetch_url(f"{base}/gone").problem
    down = fetch_url(dead, timeout=2)
    assert down.unreachable and down.problem.startswith("unreachable")

    profile = make_profile(tmp_path, None, (f"{base}/leave", f"{base}/gone", dead))
    u = Updater(profile, fetch=lambda url: fetch_url(url, timeout=2))
    result = u.check("first build")
    changes = {d["doc_id"]: d for d in result.entry["documents"]}
    assert changes["web-127-0-0-1-" + base.rsplit(":", 1)[1] + "-leave"]["change"] == "added"
    assert sum(1 for d in changes.values() if d["change"] == "held") == 1
    assert sum(1 for d in changes.values() if d["change"] == "unreachable") == 1
    assert any("25 working days" in p["text"] for p in passages_of(profile))
    # The page now answers 500: held, and the old version stays in use.
    pages["/leave"] = (500, "text/html", "error")
    again = u.check("background check")
    assert not again.applied and any("500" in d.get("reason", "") for d in again.entry["documents"])
    assert any("25 working days" in p["text"] for p in passages_of(profile))


# --- the vector store follows an update, and the gate still holds ---------------------------------


@needs_chroma
def test_vector_store_follows_by_id_and_the_gate_holds_after_an_update(tmp_path):
    folder = tmp_path / "docs"
    many = {f"policy-{i}.md": f"# Policy {i}\n\nRule {i}: staff get {i} days for reason {i * 7}.\n" for i in range(30)}
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE, **many})
    profile = make_profile(tmp_path, folder)
    store_dir = tmp_path / "vectors"
    emb = HashEmbedder()

    def factory(path):
        return r.HybridRetriever(r.Retriever.from_jsonl(path), emb, store="chroma", store_dir=store_dir)

    u = Updater(profile, retriever_factory=factory)
    u.check("first build")
    factory(profile.passages).vector_index()  # the app's first open builds the collection
    write(folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days")})
    (folder / "policy-3.md").unlink()
    u.check("background check")

    fresh = factory(profile.passages)
    store = fresh.vector_index()
    assert store.name == "chroma" and not store.rebuilt  # the update set the signature; no rebuild
    passages = passages_of(profile)
    assert store._col.count() == len(passages)
    mem = v.MemoryVectors(fresh._passage_vectors(), normalised=True)
    for q in ["annual leave days", "notice when I resign", "policy 7 reason", "Rule 12"]:
        qv = r._unit(emb.embed([q])[0])
        assert [i for i, _ in store.top(qv, 50)] == [i for i, _ in mem.top(qv, 50)]
    assert any("30 working days" in h.text for h in fresh.search("annual leave working days", 3))


# --- the running app: swap, old answers, pending answers ----------------------------------------


@pytest.fixture
def hr_app(tmp_path, monkeypatch):
    from dalil import pipeline as pl
    from dalil.app import Library, build_knowledge_base, create_app

    monkeypatch.setattr(pl, "make_retriever", lambda path, *a, **k: r.HybridRetriever(
        r.Retriever.from_jsonl(path), LetterEmbedder()))
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder)

    def build(_id=None):
        kb_obj = build_knowledge_base(profile)
        kb_obj.pipeline.drafter = __import__("dalil.draft", fromlist=["ExtractiveDrafter"]).ExtractiveDrafter()
        return kb_obj

    lib = Library(build(), {profile.id: {"name": profile.name}}, build=build)
    client = TestClient(create_app(None, library=lib, web_dir=None), base_url="http://127.0.0.1")
    client.lib, client.folder = lib, folder
    return client


def ask(client, q="How many days of annual leave do full-time employees get?"):
    qid = client.post("/api/questions", json={"question": q}).json()["id"]
    return client.get(f"/api/questions/{qid}").json()


def cites(rec, doc_id):
    return [c for s in rec["check"]["sentences"] if s["kept"] for c in s["citations"] if c.get("doc_id") == doc_id]


def test_an_update_swaps_in_and_old_answers_keep_their_text(hr_app):
    client = hr_app
    health = client.get("/api/health").json()
    assert health["knowledge_base"]["updates"]["last_change"]
    approved = ask(client)
    assert cites(approved, "annual-leave"), approved["check"]
    r1 = client.post(f"/api/questions/{approved['id']}/review", json={"decision": "approve", "reviewer": "Ana"})
    assert r1.status_code == 200
    pending = ask(client)
    old_pipeline = client.lib.active.pipeline

    write(client.folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days")})
    out = client.post("/api/knowledge-base/refresh").json()
    assert out["update"]["status"] == "applied" and out["update"]["trigger"] == "refresh button"
    assert client.lib.active.pipeline is not old_pipeline

    # A question already under way finishes on the version it started with.
    in_flight = old_pipeline.answer("How many days of annual leave do full-time employees get?")
    assert in_flight.status in ("awaiting_review", "held")

    # The same question now answers from the new text.
    again = ask(client)
    quotes = " ".join(c.get("quote", "") for c in cites(again, "annual-leave"))
    assert "30" in quotes and "25 working days" not in quotes

    # The approved answer still opens the text it was approved on, marked as changed since.
    rec = client.get(f"/api/questions/{approved['id']}").json()
    [c] = cites(rec, "annual-leave")[:1]
    assert c["changed_since"] is True and c["version"]
    page = client.get(f"/api/documents/annual-leave/pages/{c['page']}", params={"version": c["version"]}).json()
    assert "25 working days" in page["text"] and page["version"] == c["version"]
    assert "30 working days" in client.get(f"/api/documents/annual-leave/pages/{c['page']}").json()["text"]

    # The answer waiting for review cites a changed document: approving it is refused, with the reason.
    rec = client.get(f"/api/questions/{pending['id']}").json()
    assert rec["sources_changed"][0]["doc_id"] == "annual-leave"
    refused = client.post(f"/api/questions/{pending['id']}/review", json={"decision": "approve", "reviewer": "Ana"})
    assert refused.status_code == 409 and "Ask the question again" in refused.json()["detail"]
    # Rejecting it is still allowed.
    assert client.post(f"/api/questions/{pending['id']}/review",
                       json={"decision": "reject", "reviewer": "Ana"}).status_code == 200
    # A new answer cites the current version, so it can be approved.
    assert not client.get(f"/api/questions/{again['id']}").json().get("sources_changed")

    updates = client.get("/api/knowledge-base/updates").json()
    assert updates["sources"]["folder"] and updates["last_change"]
    assert {d["doc_id"] for d in updates["documents"]} == {"annual-leave", "notice"}
    assert updates["updates"][0]["documents"][0]["change"] == "changed"


def test_a_failed_update_leaves_the_old_version_in_use(hr_app, monkeypatch):
    client = hr_app
    before = client.lib.active
    write(client.folder, {"annual-leave.md": LEAVE.replace("25", "26")})

    def broken(_id):
        raise RuntimeError("model server gone")

    monkeypatch.setattr(client.lib, "build", broken)
    out = client.post("/api/knowledge-base/refresh").json()["update"]
    assert out["status"] == "failed" and "model server gone" in out["reason"]
    assert client.lib.active is before
    assert client.get("/api/knowledge-base/updates").json()["updates"][0]["status"] == "failed"


def test_a_swap_that_cannot_get_the_lock_gives_up_in_bounded_time(hr_app):
    lib = hr_app.lib
    lib.SWAP_WAIT = 0.1
    with lib._lock:
        assert lib.replace(lib.active) is False


def test_the_watcher_checks_in_the_background(hr_app):
    from dalil.app import watch

    lib = hr_app.lib
    profile = lib.active.profile
    write(hr_app.folder, {"notice.md": NOTICE.replace("4 weeks'", "6 weeks'")})
    watch(lib, {profile.id: profile}, every=1, rounds=1, tick=0)
    assert any("6 weeks" in p["text"] for p in lib.active.pipeline.passages.values())
    assert Updater(profile).log()[0]["trigger"] == "background check"


def test_knowledge_bases_without_sources_are_unchanged(tmp_path, passages):
    from dalil.app import KnowledgeBase, create_app
    from dalil.pipeline import Pipeline
    from dalil.store import Store
    from conftest import FakeRetriever

    pipeline = Pipeline(Store(tmp_path / "d.db"), FakeRetriever([]), passages, zetaris_factory=None, rules=())
    kb_obj = KnowledgeBase("uk", "UK", "United Kingdom", pipeline, {}, {}, None)
    assert "updates" not in kb_obj.summary() and kb_obj.updater is None
    client = TestClient(create_app(pipeline, web_dir=None), base_url="http://127.0.0.1")
    assert client.post("/api/knowledge-base/refresh").status_code == 409
    assert client.get("/api/knowledge-base/updates").json()["sources"] is None


# --- new_kb.py --------------------------------------------------------------------------------------


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_new_kb_builds_a_knowledge_base_that_answers_and_picks_up_a_new_file(tmp_path, monkeypatch):
    from dalil import pipeline as pl
    from dalil.app import build_knowledge_base

    monkeypatch.setattr(pl, "make_retriever", lambda path, *a, **k: r.HybridRetriever(
        r.Retriever.from_jsonl(path), LetterEmbedder()))
    new_kb = load_script("new_kb")
    folder = tmp_path / "clinic"
    write(folder, {"opening-hours.md": "# Opening hours\n\nThe clinic is open from 8am to 6pm, Monday to Friday.\n",
                   "parking.md": "# Parking\n\nPatients park free for two hours in the clinic car park.\n"})
    kb_root = tmp_path / "kb"
    kb_id = "clinic-test-update"
    shutil.rmtree(ROOT / "build" / "kb" / kb_id, ignore_errors=True)
    try:
        path = new_kb.create("Clinic test", folder=folder, kb_id=kb_id, kb_root=kb_root)
        with pytest.raises(FileExistsError):
            new_kb.create("Clinic test", folder=folder, kb_id=kb_id, kb_root=kb_root)
        profile = kb.load(kb_id, root=kb_root)
        assert json.loads(path.read_text())["sources"]["folder"] == str(folder.resolve())
        built = build_knowledge_base(profile)  # what the app does on first load
        built.pipeline.drafter = __import__("dalil.draft", fromlist=["ExtractiveDrafter"]).ExtractiveDrafter()
        rec = built.pipeline.answer("When is the clinic open?")
        assert any(c.get("doc_id") == "opening-hours" for s in rec.check["sentences"] if s["kept"]
                   for c in s["citations"])
        write(folder, {"vaccines.md": "# Vaccines\n\nFlu vaccines are given on Tuesdays without an appointment.\n"})
        result = Updater(profile).check("background check")
        assert [d["doc_id"] for d in result.entry["documents"]] == ["vaccines"]
        rebuilt = build_knowledge_base(profile)
        rebuilt.pipeline.drafter = built.pipeline.drafter
        rec = rebuilt.pipeline.answer("On which day are flu vaccines given?")
        assert any(c.get("doc_id") == "vaccines" for s in rec.check["sentences"] if s["kept"] for c in s["citations"])
    finally:
        shutil.rmtree(ROOT / "build" / "kb" / kb_id, ignore_errors=True)


# --- review round 1 ---------------------------------------------------------------------------------


def test_two_sources_with_one_document_id_are_held_not_flipped(tmp_path):
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "Annual Leave.txt": "Annual leave: 40 days.\n", "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder)
    u = Updater(profile)
    first = u.check("first build")
    held = [d for d in first.entry["documents"] if d["change"] == "held"]
    assert len(held) == 1 and "same document id" in held[0]["reason"]
    assert not u.check("again").applied  # nothing flips on the next check


def test_url_ids_keep_the_query_and_untitled_pages_are_named_by_address():
    from dalil.updates import url_doc_id, _title

    assert url_doc_id("https://x.example/page?id=1") != url_doc_id("https://x.example/page?id=2")
    assert _title("x.pdf", b"%PDF-1.4", fallback=False) == ""


def test_a_missing_folder_keeps_its_documents(tmp_path, local_site):
    base, _ = local_site
    folder = tmp_path / "share"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder, (f"{base}/leave",))
    u = Updater(profile, fetch=lambda url: fetch_url(url, timeout=2))
    u.check("first build")
    shutil.rmtree(folder)  # the share is not mounted for a moment
    result = u.check("background check")
    assert not result.applied and any("cannot be read" in d.get("reason", "") for d in result.entry["documents"])
    assert {p["doc_id"] for p in passages_of(profile)} >= {"annual-leave", "notice"}


@needs_chroma
def test_a_heading_change_updates_the_vectors(tmp_path):
    folder = tmp_path / "docs"
    text = "Booking leave\nBook leave through the HR portal two weeks ahead.\n"
    write(folder, {"leave.md": text, **{f"p{i}.md": f"Rule {i}: {i} days.\n" for i in range(5)}})
    profile = make_profile(tmp_path, folder)
    store_dir = tmp_path / "vectors"
    emb = HashEmbedder()

    def factory(path):
        return r.HybridRetriever(r.Retriever.from_jsonl(path), emb, store="chroma", store_dir=store_dir)

    u = Updater(profile, retriever_factory=factory)
    u.check("first build")
    factory(profile.passages).vector_index()
    passages = passages_of(profile)
    # Same passage text, another heading: what is embedded changed.
    import dalil.updates as up
    calls = {}
    real = v.apply_delta

    def spy(directory, upserts, deletes, sig, count, expected=None):
        calls["upserts"] = set(upserts)
        return real(directory, upserts, deletes, sig, count, expected=expected)

    old = [dict(p) for p in passages]
    for p in passages:
        if p["doc_id"] == "leave":
            p["heading"] = "Holidays"
    up_ok = u  # the updater compares the embedded text, heading included
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(v, "apply_delta", spy)
    try:
        Path(profile.passages).write_text("".join(json.dumps(p) + "\n" for p in passages), "utf-8")
        up_ok._update_vectors(passages, old)
    finally:
        mp.undo()
    assert any(pid.startswith("leave:") for pid in calls["upserts"])


def test_an_arabic_pdf_is_extracted_with_its_reading_order_repaired(tmp_path, monkeypatch):
    import dalil.updates as up
    from dalil.updates import SourceDoc

    seen = []

    def fake_extract(row, corpus_dir):
        seen.append(row["language"])
        return {"doc_id": "circular", "kind": "pdf", "pages": [{"page": 1, "text": "تعميم بشأن الإجازات السنوية للموظفين"}],
                "char_count": 30, "language": row["language"], "sha256": row["sha256"]}

    monkeypatch.setattr(up.corpus, "extract_document", fake_extract)
    folder = tmp_path / "docs"
    folder.mkdir()
    u = Updater(make_profile(tmp_path, folder))
    u.dir.mkdir(parents=True, exist_ok=True)
    out = u._extract(SourceDoc("circular", "circular.pdf", "folder", data=b"%PDF"))
    assert seen == ["en", "ar"] and out["record"]["language"] == "ar"


@needs_chroma
def test_refresh_moves_the_replaced_version_to_memory_before_the_store_changes(hr_app, tmp_path, monkeypatch):
    lib = hr_app.lib
    old = lib.active
    retired = []
    monkeypatch.setattr(old.pipeline.retriever, "retire", lambda: retired.append(True))
    import dalil.updates as up

    def run_hook(self, passages, old_passages):
        if self.before_vectors:
            self.before_vectors()

    monkeypatch.setattr(up.Updater, "_update_vectors", run_hook)
    write(hr_app.folder, {"notice.md": NOTICE.replace("4 weeks'", "5 weeks'")})
    assert lib.refresh(old.id, "refresh button")["status"] == "applied"
    assert retired == [True] and lib.active is not old


def test_retire_keeps_the_old_vectors_in_memory():
    hyb = r.HybridRetriever(r.Retriever(__import__("test_retrieve").PASSAGES), HashEmbedder())
    hyb.search("visa", 2)
    before = hyb.search("gratuity", 3)
    hyb.retire()
    assert hyb.search("gratuity", 3) == before and hyb.vector_index().name == "memory"


def test_one_refresh_at_a_time_per_knowledge_base(hr_app):
    lib = hr_app.lib
    lib.REFRESH_WAIT = 0.1
    lock = lib._refresh_locks.setdefault(lib.active.id, threading.Lock())
    with lock:
        assert lib.refresh(lib.active.id, "refresh button")["status"] == "busy"


def test_the_log_keeps_the_last_entries(tmp_path, monkeypatch):
    import dalil.updates as up

    monkeypatch.setattr(up, "LOG_KEEP", 3)
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE})
    u = Updater(make_profile(tmp_path, folder))
    for n in range(5):
        write(folder, {"annual-leave.md": LEAVE + f"\nVersion {n} of this policy.\n"})
        u.check(f"check {n}")
    assert len(u.log_path.read_text().splitlines()) == 3 and u.log()[0]["trigger"] == "check 4"


# --- review round 2 ---------------------------------------------------------------------------------


def test_one_unreadable_source_is_held_and_the_rest_still_update(tmp_path, monkeypatch):
    import http.client
    import os
    import dalil.updates as up

    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})

    def broken(url):
        raise http.client.IncompleteRead(b"partial")

    profile = make_profile(tmp_path, folder, ("https://broken.example/page",))
    u = Updater(profile, fetch=broken)
    u.check("first build")
    write(folder, {"annual-leave.md": LEAVE.replace("25", "27")})
    locked = folder / "notice.md"
    os.chmod(locked, 0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("this user can read a file with no permissions")
        result = u.check("background check")
    finally:
        os.chmod(locked, 0o644)
    changes = {d["doc_id"]: d for d in result.entry["documents"]}
    assert changes["annual-leave"]["change"] == "changed" and result.applied
    assert changes["notice"]["change"] == "held" and "cannot be read" in changes["notice"]["reason"]
    assert any(d["change"] == "held" and "IncompleteRead" in d.get("reason", "") for d in changes.values())
    assert any(p["doc_id"] == "notice" for p in passages_of(profile))  # kept, not removed

    def raising_urlopen(*a, **k):
        raise http.client.BadStatusLine("garbage")

    monkeypatch.setattr(up, "urlopen", raising_urlopen)
    assert "BadStatusLine" in fetch_url("https://x.example/").problem


@needs_chroma
def test_a_retired_retriever_never_opens_the_store(tmp_path):
    folder = tmp_path / "store"
    hyb = r.HybridRetriever(r.Retriever(__import__("test_retrieve").PASSAGES), HashEmbedder(), store="chroma",
                            store_dir=folder)
    hyb.retire()  # replaced before it ever searched
    hits = hyb.search("gratuity", 2)
    assert hits and hyb.last_search["store"] == "keywords" and not folder.exists()


def test_the_files_hash_is_taken_before_the_files_are_read(hr_app, monkeypatch):
    import dalil.app as app_mod

    profile = hr_app.lib.active.profile
    before = app_mod._files_hash(profile)
    real = app_mod.load_documents

    def update_during_load(path):
        out = real(path)
        with open(profile.passages, "a", encoding="utf-8") as fh:  # a standalone update lands now
            fh.write("\n")
        return out

    monkeypatch.setattr(app_mod, "load_documents", update_during_load)
    kb_obj = app_mod.build_knowledge_base(profile)
    assert kb_obj.files_hash == before != app_mod._files_hash(profile)  # the next check rebuilds


def test_a_repeated_failure_is_logged_once(hr_app, monkeypatch):
    lib = hr_app.lib
    write(hr_app.folder, {"annual-leave.md": LEAVE.replace("25", "26")})

    def broken(_id):
        raise RuntimeError("model server gone")

    monkeypatch.setattr(lib, "build", broken)
    for _ in range(3):
        assert lib.refresh(lib.active.id, "background check")["status"] == "failed"
    failures = [e for e in Updater(lib.active.profile).log(50) if e["status"] == "failed"]
    assert len(failures) == 1


def test_a_version_on_a_knowledge_base_without_versions_is_not_found(tmp_path, passages):
    from dalil.app import KnowledgeBase
    from dalil.pipeline import Pipeline
    from dalil.store import Store
    from conftest import FakeRetriever

    pipeline = Pipeline(Store(tmp_path / "d.db"), FakeRetriever([]), passages, zetaris_factory=None, rules=())
    kb_obj = KnowledgeBase("uk", "UK", "UK", pipeline, {"doc-a": {"pages": {1: "text"}}}, {}, None)
    assert kb_obj.page("doc-a", 1) is not None and kb_obj.page("doc-a", 1, "a" * 64) is None


def test_a_removed_document_loses_its_stored_file_whatever_its_name(tmp_path):
    folder = tmp_path / "docs"
    write(folder, {"Leave Policy.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder)
    u = Updater(profile)
    u.check("first build")
    assert (u.files / "Leave Policy.md").is_file()
    (folder / "Leave Policy.md").unlink()
    u.check("background check")
    assert not (u.files / "Leave Policy.md").exists()


def test_update_kb_reports_a_missing_app_in_one_line():
    import subprocess

    port = free_port()
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "update_kb.py"), "--app", f"http://127.0.0.1:{port}"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and "no app answers" in out.stderr and "Traceback" not in out.stderr


# --- review round 3 ---------------------------------------------------------------------------------


def test_a_file_name_with_no_ascii_letters_gets_a_stable_id(tmp_path):
    from dalil.updates import folder_doc

    folder = tmp_path / "docs"
    write(folder, {"سياسة.md": "# سياسة الإجازات\n\nيحصل الموظف على 25 يوم إجازة سنوية مدفوعة الأجر.\n", "notice.md": NOTICE})
    did, stored = folder_doc("سياسة.md")
    assert did.startswith("file-") and stored == did + ".md" and folder_doc("سياسة.md") == (did, stored)
    profile = make_profile(tmp_path, folder)
    u = Updater(profile)
    result = u.check("first build")
    assert {d["doc_id"]: d["change"] for d in result.entry["documents"]} == {did: "added", "notice": "added"}
    assert u.check("again").entry["status"] == "no_change"
    assert (u.files / stored).is_file()


@needs_chroma
def test_a_delta_is_applied_only_on_top_of_the_previous_passages(tmp_path):
    vecs = [[float(i == j) for j in range(6)] for i in range(4)]
    store = v.ChromaVectors(tmp_path / "s", [f"p{i}" for i in range(4)], "sig-1", lambda: vecs)
    # The collection is at sig-1, but the update was computed from sig-0's passages.
    assert v.apply_delta(tmp_path / "s", {"p0": [0.0, 1, 0, 0, 0, 0]}, [], "sig-2", 4, expected="sig-0") is False
    assert store._client.get_collection(v.COLLECTION, embedding_function=None).metadata["dalil_signature"] == "stale"
    assert v.ChromaVectors(tmp_path / "s", [f"p{i}" for i in range(4)], "sig-2", lambda: vecs).rebuilt
    # At the expected signature, the delta goes on and the new signature with it.
    assert v.apply_delta(tmp_path / "s", {"p0": [0.0, 1, 0, 0, 0, 0]}, [], "sig-3", 4, expected="sig-2") is True


def test_long_addresses_sharing_their_start_get_different_ids():
    from dalil.updates import url_doc_id

    base = "https://www.example.gov/services/employment/policies/human-resources/annual-leave-and-holidays/"
    assert url_doc_id(base + "part-one") != url_doc_id(base + "part-two")
    assert url_doc_id(base + "part-one") == url_doc_id(base + "part-one")


def test_a_redirect_is_held_with_where_it_goes(local_site):
    base, pages = local_site
    import http.server

    pages["/moved"] = (302, "text/html", "")
    doc = fetch_url(f"{base}/moved", timeout=5)
    assert doc.data is None and "redirects (302)" in doc.problem


def test_an_empty_folder_does_not_remove_its_documents(tmp_path, local_site):
    base, _ = local_site
    folder = tmp_path / "share"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder, (f"{base}/leave",))
    u = Updater(profile, fetch=lambda url: fetch_url(url, timeout=2))
    u.check("first build")
    for f in folder.iterdir():
        f.unlink()  # an empty mount point
    result = u.check("background check")
    assert not result.applied and any("every document in the folder" in d.get("reason", "")
                                      for d in result.entry["documents"])
    assert {"annual-leave", "notice"} <= {p["doc_id"] for p in passages_of(profile)}


def test_a_held_version_can_be_accepted_exactly_and_is_not_extracted_again(tmp_path, monkeypatch):
    import dalil.updates as up

    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    u = Updater(make_profile(tmp_path, folder))
    u.check("first build")
    short = "# Annual leave\n\nAsk HR.\n"
    write(folder, {"annual-leave.md": short})
    u.check("background check")
    [held] = u.held()
    assert held["doc_id"] == "annual-leave" and "under half" in held["reason"]
    calls = []
    real = up.Updater._extract
    monkeypatch.setattr(up.Updater, "_extract", lambda self, src: calls.append(src.doc_id) or real(self, src))
    again = u.check("background check")
    assert calls == [] and again.entry["documents"][0]["change"] == "held"
    with pytest.raises(ValueError):
        u.accept("annual-leave", "0" * 64, "Ana")
    write(folder, {"annual-leave.md": short + "\n"})  # changed again after it was shown
    with pytest.raises(ValueError):
        u.accept("annual-leave", held["sha"], "Ana")
    write(folder, {"annual-leave.md": short})
    done = u.accept("annual-leave", held["sha"], "Ana")
    assert done.applied and "accepted by Ana" in done.entry["documents"][0]["reason"]
    assert done.entry["trigger"] == "accepted by Ana" and u.held() == []
    assert any("Ask HR" in p["text"] for p in passages_of(u.profile))


def test_the_app_applies_a_held_version_a_reviewer_accepts(hr_app):
    client = hr_app
    write(client.folder, {"annual-leave.md": "# Annual leave\n\nAsk HR.\n"})
    client.post("/api/knowledge-base/refresh")
    held = client.get("/api/knowledge-base/updates").json()["held"]
    assert held and held[0]["doc_id"] == "annual-leave"
    bad = client.post("/api/knowledge-base/updates/accept",
                      json={"doc_id": "annual-leave", "sha256": "0" * 64, "reviewer": "Ana"})
    assert bad.status_code == 409
    ok = client.post("/api/knowledge-base/updates/accept",
                     json={"doc_id": "annual-leave", "sha256": held[0]["sha"], "reviewer": "Ana"})
    assert ok.status_code == 200 and ok.json()["update"]["status"] == "applied"
    assert any("Ask HR" in p["text"] for p in client.lib.active.pipeline.passages.values())
    assert client.get("/api/knowledge-base/updates").json()["held"] == []


def test_update_kb_accepts_a_held_version_from_a_terminal(tmp_path, monkeypatch, capsys):
    update_kb = load_script("update_kb")
    folder = tmp_path / "docs"
    write(folder, {"annual-leave.md": LEAVE, "notice.md": NOTICE})
    profile = make_profile(tmp_path, folder)
    Updater(profile).check("first build")
    write(folder, {"annual-leave.md": "# Annual leave\n\nAsk HR.\n"})
    Updater(profile).check("background check")
    monkeypatch.setattr(update_kb.kbmod, "load", lambda kb_id: profile)
    monkeypatch.setattr(sys, "argv", ["update_kb.py", "hr-test", "--accept", "annual-leave", "--reviewer", "Ana"])
    update_kb.main()
    assert "applied" in capsys.readouterr().out and Updater(profile).held() == []


def test_small_settings_checks(tmp_path):
    from dalil.updates import _write_atomic

    assert watch_seconds({"DALIL_KB_WATCH_SECONDS": "inf"}) == 0
    assert watch_seconds({"DALIL_KB_WATCH_SECONDS": "nan"}) == 0
    base = {"id": "x", "name": "X", "country": "X", "audience": "x"}
    assert kb.parse({**base, "sources": {"folder": "kb/x", "check_every_seconds": 5}}).sources.check_every_seconds == 5
    for bad in ({"check_every_seconds": 5, "check_every_minutes": 1}, {"check_every_seconds": 0.5},
                {"check_every_minutes": 0.001}):
        with pytest.raises(kb.ProfileError):
            kb.parse({**base, "sources": {"folder": "kb/x", **bad}})
    target = tmp_path / "f.txt"
    target.write_text("old")
    target.chmod(0o600)
    _write_atomic(target, "new")
    assert target.read_text() == "new" and (target.stat().st_mode & 0o777) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["f.txt"]


# --- the window between the files and the swap (stage kit trial) ---------------------------------------


@pytest.fixture
def reuse_on(monkeypatch):
    monkeypatch.setenv("DALIL_REUSE_APPROVED", "1")


def test_nothing_reports_a_change_before_the_new_version_answers(reuse_on, hr_app):
    client, lib = hr_app, hr_app.lib
    approved = ask(client)
    assert client.post(f"/api/questions/{approved['id']}/review",
                       json={"decision": "approve", "reviewer": "Ana"}).status_code == 200
    assert client.post("/api/questions", json={"question": approved["question"]}).json()["status"] == "reused"
    waiting = ask(client, "How much notice must I give after probation?")
    before_health = client.get("/api/health").json()["knowledge_base"]["updates"]["last_change"]
    before_docs = client.get("/api/knowledge-base/updates").json()["documents"]
    seen = {}
    real_build = lib.build

    def slow_build(kb_id):
        # Files are on disk now, the new version is not in use yet.
        seen["health"] = client.get("/api/health").json()["knowledge_base"]["updates"]["last_change"]
        seen["docs"] = client.get("/api/knowledge-base/updates").json()["documents"]
        seen["log"] = client.get("/api/knowledge-base/updates").json()["updates"][0]["trigger"]
        seen["reuse"] = client.post("/api/questions", json={"question": approved["question"]}).json()["status"]
        seen["approve"] = client.post(f"/api/questions/{waiting['id']}/review",
                                      json={"decision": "approve", "reviewer": "Ana"}).status_code
        return real_build(kb_id)

    lib.build = slow_build
    write(client.folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days"),
                          "notice.md": NOTICE.replace("4 weeks'", "5 weeks'")})
    assert lib.refresh(lib.active.id, "background check")["status"] == "applied"
    assert seen["health"] == before_health and seen["docs"] == before_docs and seen["log"] == "first build"
    assert seen["reuse"] != "reused"  # the old approval is not reused while the files are newer
    assert seen["approve"] == 409  # the waiting answer's source changed on disk
    # Once swapped: the change is reported and the next question answers from the new text.
    assert client.get("/api/health").json()["knowledge_base"]["updates"]["last_change"] != before_health
    again = ask(client)
    assert again["status"] == "awaiting_review" and not again.get("reused_from")
    assert "30" in " ".join(c.get("quote", "") for c in cites(again, "annual-leave"))
    old = client.get(f"/api/questions/{approved['id']}").json()
    assert all(c["changed_since"] for c in cites(old, "annual-leave"))


def test_an_approval_is_not_reused_once_a_source_file_changes_even_before_the_check(reuse_on, hr_app):
    client = hr_app
    approved = ask(client)
    client.post(f"/api/questions/{approved['id']}/review", json={"decision": "approve", "reviewer": "Ana"})
    assert client.post("/api/questions", json={"question": approved["question"]}).json()["status"] == "reused"
    write(client.folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days")})
    # No check has run: the files under build/ are unchanged, only the source folder.
    out = client.post("/api/questions", json={"question": approved["question"]}).json()
    assert out["status"] != "reused"
    skipped = [a for a in client.get(f"/api/questions/{out['id']}").json()["audit"] if a["kind"] == "reuse_skipped"]
    assert "source document changed" in skipped[0]["detail"]["why"]


def test_a_reused_answer_keeps_the_versions_of_the_approval_it_copies(reuse_on, hr_app):
    client = hr_app
    approved = ask(client)
    client.post(f"/api/questions/{approved['id']}/review", json={"decision": "approve", "reviewer": "Ana"})
    reused_id = client.post("/api/questions", json={"question": approved["question"]}).json()["id"]
    reused = client.get(f"/api/questions/{reused_id}").json()
    assert reused["status"] == "reused" and reused["reused_from"] == approved["id"]
    write(client.folder, {"annual-leave.md": LEAVE.replace("25 working days", "30 working days")})
    assert client.post("/api/knowledge-base/refresh").json()["update"]["status"] == "applied"
    rec = client.get(f"/api/questions/{reused_id}").json()
    assert rec["sources_changed"][0]["doc_id"] == "annual-leave"
    [c] = cites(rec, "annual-leave")[:1]
    assert c["changed_since"] is True and c["version"]
    page = client.get(f"/api/documents/annual-leave/pages/{c['page']}", params={"version": c["version"]}).json()
    assert "25 working days" in page["text"]
    after = client.post("/api/questions", json={"question": approved["question"]}).json()
    assert after["status"] != "reused"


def test_the_documents_list_says_added_until_a_document_changes(hr_app):
    docs = {d["doc_id"]: d["change"] for d in hr_app.get("/api/knowledge-base/updates").json()["documents"]}
    assert docs == {"annual-leave": "added", "notice": "added"}
    write(hr_app.folder, {"notice.md": NOTICE.replace("4 weeks'", "5 weeks'")})
    hr_app.post("/api/knowledge-base/refresh")
    docs = {d["doc_id"]: d["change"] for d in hr_app.get("/api/knowledge-base/updates").json()["documents"]}
    assert docs == {"annual-leave": "added", "notice": "changed"}


def test_an_older_state_reads_added_or_changed_from_the_update_log(hr_app):
    import json as _json

    write(hr_app.folder, {"notice.md": NOTICE.replace("4 weeks'", "5 weeks'")})
    hr_app.post("/api/knowledge-base/refresh")
    u = Updater(hr_app.lib.active.profile)
    state = u.state()
    state.pop("document_changes")  # as a state file written before this change
    u.state_path.write_text(_json.dumps(state))
    docs = {d["doc_id"]: d["change"] for d in hr_app.get("/api/knowledge-base/updates").json()["documents"]}
    assert docs == {"annual-leave": "added", "notice": "changed"}

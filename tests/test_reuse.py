"""Reuse of approved answers (dalil/reuse.py), with a fake retriever and the
extractive drafter. All text is synthetic."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import PASSAGES, FakeRetriever, hit
from dalil import reuse
from dalil.app import create_app
from dalil.pipeline import Pipeline
from dalil.store import ReviewError, Store

Q = "How early can I renew my resident card?"
FAMILY = "Can a Golden Visa holder sponsor their family members?"
PARENTS = "Can a Golden Visa holder sponsor their parents?"
ARABIC = "متى يمكنني تجديد بطاقة الإقامة؟"


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "dalil.db")


AR_TEXT = "يمكن تجديد بطاقة الإقامة قبل ستة أشهر من انتهائها."
AR_PASSAGE = {"passage_id": "doc-b:p1:1", "doc_id": "doc-b", "page": 1, "start": 0, "end": len(AR_TEXT),
              "heading": None, "text": AR_TEXT}
EN_TEXT = "The resident card can be renewed up to six months before it expires."


class CitingDrafter:
    """Writes one sentence that quotes a passage word for word, in the
    question's language, so every answer can be approved."""

    def draft(self, question, hits, data, notes=(), english=""):
        ar = any("\u0600" <= ch <= "\u06ff" for ch in question)
        pid, text = ("doc-b:p1:1", AR_TEXT) if ar else ("doc-a:p1:1", EN_TEXT)
        return [{"text": text, "kind": "claim", "citations": [{"passage_id": pid, "quote": text}]}]


def make(store, passages, on=True, kb="uae", fp="fp-1"):
    passages = {**passages, AR_PASSAGE["passage_id"]: dict(AR_PASSAGE)}
    hits = [hit(PASSAGES[0], 20.0), hit(PASSAGES[1], 15.0), hit(AR_PASSAGE, 14.0)]
    return Pipeline(store, FakeRetriever(hits), passages,
                    drafter=CitingDrafter(), zetaris_factory=None, reuse_approved=on, kb_id=kb, fingerprint=fp)


def approved(p, question=Q, reviewer="Mariam"):
    rec = p.answer(question)
    assert rec.status == "awaiting_review", rec.check
    p.store.review(rec.id, "approve", reviewer)
    return rec


def kinds(store, qid):
    return [e["kind"] for e in store.get(qid)["audit"]]


def test_key_is_exact_after_light_normalising():
    assert reuse.key("  Can I  RENEW\tmy card?? ") == reuse.key("can i renew my card")
    assert reuse.key("ＣＡＮ I renew my card.") == reuse.key("can i renew my card")
    assert reuse.key("متى يمكنني التجديد؟") == "متى يمكنني التجديد"
    assert reuse.key(FAMILY) != reuse.key(PARENTS)
    assert reuse.key("Can I renew my card?") != reuse.key("Can I renew my car?")


def test_switch_is_off_unless_said_yes():
    assert not reuse.enabled({})
    assert not reuse.enabled({reuse.ENV: "0"})
    assert reuse.enabled({reuse.ENV: "1"}) and reuse.enabled({reuse.ENV: "true"})


def test_fingerprint_changes_with_any_file(tmp_path):
    m, ps, od = tmp_path / "MANIFEST.csv", tmp_path / "passages.jsonl", tmp_path / "open"
    od.mkdir()
    m.write_text("file,sha256\na.html,111\n", encoding="utf-8")
    ps.write_text('{"passage_id": "a"}\n', encoding="utf-8")
    (od / "t.csv").write_text("x\n1\n", encoding="utf-8")
    first = reuse.fingerprint(m, ps, od)
    assert first == reuse.fingerprint(m, ps, od)
    (od / ".DS_Store").write_bytes(b"ignored")
    assert first == reuse.fingerprint(m, ps, od)
    for path, text in ((m, "file,sha256\na.html,222\n"), (m, "file,sha256,title\na.html,111,New title\n"), (ps, '{"passage_id": "b"}\n'), (od / "t.csv", "x\n2\n")):
        old = path.read_text(encoding="utf-8")
        path.write_text(text, encoding="utf-8")
        assert reuse.fingerprint(m, ps, od) != first
        path.write_text(old, encoding="utf-8")
    assert reuse.fingerprint(m, ps, od) == first


def test_mode_off_changes_nothing(store, passages):
    p = make(store, passages, on=False)
    first = approved(p)
    again = p.answer(Q)
    assert again.status == "awaiting_review" and again.id != first.id
    assert "reuse_skipped" not in kinds(store, again.id) and "reused" not in kinds(store, again.id)
    assert kinds(store, again.id) == ["screened", "retrieved", "drafted", "verified", "queued"]
    with store._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM reuse_keys").fetchone()[0] == 0
    assert p.review_mode == {"reuse_approved": False, "label": "Review mode: every answer is reviewed"}


def test_exact_repeat_is_reused_with_one_audit_event(store, passages):
    p = make(store, passages)
    first = approved(p)
    again = p.answer("  how early can I renew my RESIDENT card  ")
    assert again.status == "reused"
    rec = store.get(again.id)
    src = store.get(first.id)
    assert rec["check"] == src["check"] and rec["draft"] == src["draft"] and rec["retrieval"] == src["retrieval"]
    assert rec["reused_from"] == first.id and rec["review"] is None
    # No search, writer or checker ran: only the screener, the reuse and the delivery.
    assert kinds(store, again.id) == ["screened", "reused", "delivered"]
    event = next(e for e in rec["audit"] if e["kind"] == "reused")["detail"]
    assert event == {"source_id": first.id, "approved_by": "Mariam", "approved_at": src["review"]["at"],
                     "match": "exact", "fingerprint_matched": True, "fingerprint": "fp-1",
                     "writer_ran": False, "checker_ran": False}
    assert not any(q["status"] == "awaiting_review" for q in store.list() if q["id"] == again.id)
    # A reused answer can be neither approved nor rejected.
    with pytest.raises(ReviewError):
        store.review(again.id, "approve", "Omar")
    with pytest.raises(ReviewError):
        store.review(again.id, "reject", "Omar")


def test_family_and_parents_never_match(store, passages):
    p = make(store, passages)
    approved(p, FAMILY)
    rec = p.answer(PARENTS)
    assert rec.status == "awaiting_review"
    assert store.get(rec.id)["audit"][1]["detail"]["why"] == "no reviewed answer to this exact question"


def test_other_knowledge_base_is_not_reused(store, passages):
    approved(make(store, passages, kb="uae"))
    rec = make(store, passages, kb="uk").answer(Q)
    assert rec.status == "awaiting_review"


def test_changed_fingerprint_is_not_reused(store, passages):
    approved(make(store, passages, fp="fp-1"))
    rec = make(store, passages, fp="fp-2").answer(Q)
    assert rec.status == "awaiting_review"
    assert "knowledge base changed" in store.get(rec.id)["audit"][1]["detail"]["why"]


def test_no_fingerprint_means_no_reuse(store, passages):
    approved(make(store, passages))
    rec = make(store, passages, fp=None).answer(Q)
    assert rec.status == "awaiting_review"


def test_redacted_question_is_never_stored_or_reused(store, passages):
    p = make(store, passages)
    asked = "My ID is 784-1990-1234567-1, how early can I renew my resident card?"
    first = p.answer(asked)
    store.review(first.id, "approve", "Mariam")
    with store._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM reuse_keys").fetchone()[0] == 0
    rec = p.answer(asked)
    assert rec.status != "reused"
    assert "personal data" in store.get(rec.id)["audit"][1]["detail"]["why"]


def test_rejected_newest_review_is_not_reused(store, passages):
    p = make(store, passages)
    approved(p)
    assert p.answer(Q).status == "reused"
    # A later answer to the same question that a reviewer rejected: asked with
    # reuse off so it took the normal path, then marked as the same key.
    later = make(store, passages, on=False).answer(Q)
    store.mark_reusable(later.id, "uae", reuse.key(Q), "en", "fp-1")
    store.review(later.id, "reject", "Omar", "wrong")
    rec = p.answer(Q)
    assert rec.status == "awaiting_review"
    assert store.get(rec.id)["audit"][1]["detail"]["why"] == "the newest review of this question rejected it"


def test_rejected_only_is_not_reused(store, passages):
    p = make(store, passages)
    first = p.answer(Q)
    store.review(first.id, "reject", "Omar", "wrong")
    assert p.answer(Q).status == "awaiting_review"


def test_stopped_reuse_takes_the_normal_path(store, passages):
    p = make(store, passages)
    first = approved(p)
    reused = p.answer(Q)
    assert reused.status == "reused"
    assert store.stop_reuse(reused.id, "Omar", "the fee changed") == first.id
    with pytest.raises(ReviewError):
        store.stop_reuse(first.id, "Omar")
    for qid in (first.id, reused.id):
        ev = next(e for e in store.get(qid)["audit"] if e["kind"] == "reuse_stopped")["detail"]
        assert ev == {"source_id": first.id, "reviewer": "Omar", "note": "the fee changed", "asked_on": reused.id,
                      "approvals_stopped": [first.id]}
    assert store.get(reused.id)["reuse_stopped"]["reviewer"] == "Omar"
    again = p.answer(Q)
    assert again.status == "awaiting_review"
    assert "stopped" in store.get(again.id)["audit"][1]["detail"]["why"]
    # A new approval of the same question is reused again.
    store.review(again.id, "approve", "Omar")
    assert p.answer(Q).status == "reused"


def test_only_approved_or_reused_answers_can_be_stopped(store, passages):
    p = make(store, passages)
    rec = p.answer(Q)
    with pytest.raises(ReviewError):
        store.stop_reuse(rec.id, "Omar")


def test_arabic_exact_repeat_is_reused_and_english_is_not(store, passages):
    p = make(store, passages)
    first = approved(p, ARABIC)
    again = p.answer("متى يمكنني تجديد بطاقة الإقامة")
    assert again.status == "reused" and store.get(again.id)["reused_from"] == first.id
    assert p.answer(Q).status == "awaiting_review"


def test_fixed_replies_and_held_answers_are_never_stored(store, passages):
    p = make(store, passages)
    for q in ("How long can I stay?", "How do I get around the rules to avoid the fine?"):
        rec = p.answer(q)
        if rec.status == "awaiting_review":
            store.review(rec.id, "approve", "Mariam")
    with store._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM reuse_keys").fetchone()[0] == 0


def test_app_shows_mode_and_stops_reuse(tmp_path, passages):
    store = Store(tmp_path / "dalil.db")
    p = make(store, passages)
    tc = TestClient(create_app(p, web_dir=None, zetaris_probe=lambda: False), base_url="http://127.0.0.1")
    assert tc.get("/api/health").json()["review_mode"] == {"reuse_approved": True,
                                                           "label": "Review mode: approved answers are reused"}
    first = tc.post("/api/questions", json={"question": Q}).json()
    tc.post(f"/api/questions/{first['id']}/review", json={"decision": "approve", "reviewer": "Mariam"})
    again = tc.post("/api/questions", json={"question": Q}).json()
    assert again["status"] == "reused"
    assert tc.get(f"/api/questions/{again['id']}").json()["reused_from"] == first["id"]
    r = tc.post(f"/api/questions/{again['id']}/stop-reuse", json={"reviewer": "Omar", "note": "check the fee"})
    assert r.status_code == 200 and r.json()["reuse_stopped"]["note"] == "check the fee"
    assert tc.post(f"/api/questions/{again['id']}/stop-reuse", json={"reviewer": "Omar"}).status_code == 409
    assert tc.post("/api/questions", json={"question": Q}).json()["status"] == "awaiting_review"


def test_stop_covers_every_approval_of_the_question(store, passages):
    p = make(store, passages)
    # Two answers to the same question, drafted before either was reviewed.
    a, b = p.answer(Q), p.answer(Q)
    store.review(a.id, "approve", "Mariam")
    reused = p.answer(Q)
    assert store.get(reused.id)["reused_from"] == a.id
    store.review(b.id, "approve", "Mariam")
    store.stop_reuse(reused.id, "Omar", "check it")
    assert p.answer(Q).status == "awaiting_review"


def test_stop_is_refused_on_an_answer_that_was_never_reusable(store, passages):
    p = make(store, passages)
    rec = p.answer("My ID is 784-1990-1234567-1, how early can I renew my resident card?")
    store.review(rec.id, "approve", "Mariam")
    assert store.get(rec.id)["reusable"] is False
    with pytest.raises(ReviewError):
        store.stop_reuse(rec.id, "Omar")


def test_a_stop_after_the_lookup_still_blocks_the_copy(store, passages):
    p = make(store, passages)
    first = approved(p)
    found = store.reusable("uae", reuse.key(Q))
    store.stop_reuse(first.id, "Omar")
    qid = store.create_question(Q, [])
    with pytest.raises(ReviewError):
        store.reuse(qid, found, "fp-1")


def test_answers_with_live_open_data_are_never_recorded(store, passages):
    from conftest import FakeZetaris
    p = make(store, passages)
    p.zetaris_factory = lambda: FakeZetaris()
    rec = p.answer("How many Emirates ID cards are renewed in a year, and how early can I renew mine?")
    assert rec.data and any(d["rows"] for d in rec.data)
    with store._conn() as c:
        assert c.execute("SELECT COUNT(*) FROM reuse_keys").fetchone()[0] == 0


def test_a_pipeline_built_directly_ignores_the_environment(store, passages, monkeypatch):
    monkeypatch.setenv(reuse.ENV, "1")
    p = Pipeline(store, FakeRetriever([hit(PASSAGES[0], 20.0)]), passages, drafter=CitingDrafter(),
                 zetaris_factory=None)
    assert p.reuse_approved is False
    rec = p.answer(Q)
    assert "reuse_skipped" not in kinds(store, rec.id)


def test_a_committed_reuse_never_falls_back_to_the_normal_path(store, passages, monkeypatch):
    p = make(store, passages)
    approved(p)

    def broken(*a, **k):
        raise RuntimeError("read failed")
    monkeypatch.setattr(store, "get", broken)
    rec = p.answer(Q)
    monkeypatch.undo()
    assert rec.status == "reused" and rec.check["status"]
    assert kinds(store, rec.id) == ["screened", "reused", "delivered"]


def test_a_later_rejection_of_an_unrecorded_answer_blocks_reuse(store, passages):
    p = make(store, passages)
    approved(p)
    later = make(store, passages, on=False).answer(Q)  # drafted with reuse off: never recorded
    store.review(later.id, "reject", "Omar", "the guidance changed")
    rec = p.answer(Q)
    assert rec.status == "awaiting_review"
    assert store.get(rec.id)["audit"][1]["detail"]["why"] == "the newest review of this question rejected it"


def test_open_data_is_hashed_again_when_the_source_loads_it(tmp_path, store, passages):
    od = tmp_path / "open"
    od.mkdir()
    (od / "t.csv").write_text("x\n1\n", encoding="utf-8")
    p = make(store, passages, fp=None)
    p._kb_files = (None, None, od)
    p.refresh_fingerprint()
    first = p.fingerprint
    (od / "t.csv").write_text("x\n2\n", encoding="utf-8")
    from conftest import FakeZetaris
    p.zetaris_factory = lambda: FakeZetaris()
    p.data_source()
    assert p.fingerprint != first

"""The audit store: every question, what was found, drafted and checked, and
every decision, in SQLite at build/dalil.db (git-ignored).

Only the redacted question is ever written. audit_events is append-only:
triggers refuse UPDATE and DELETE on it, so a step, once recorded, stays.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "build" / "dalil.db"

# "reused": answered from an earlier approval (dalil/reuse.py), never reviewed itself.
STATUSES = ("held", "awaiting_review", "approved", "rejected", "reused")

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    question_redacted TEXT NOT NULL,
    flags TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (
    question_id TEXT PRIMARY KEY REFERENCES questions(id),
    retrieval TEXT NOT NULL,
    data TEXT NOT NULL,
    draft TEXT NOT NULL,
    "check" TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    question_id TEXT PRIMARY KEY REFERENCES questions(id),
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject')),
    reviewer TEXT NOT NULL,
    note TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL REFERENCES questions(id),
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
-- Reuse of approved answers (dalil/reuse.py). A row here only says the
-- question could be reused once approved; the approval is in reviews.
CREATE TABLE IF NOT EXISTS reuse_keys (
    question_id TEXT PRIMARY KEY REFERENCES questions(id),
    kb TEXT NOT NULL,
    key TEXT NOT NULL,
    language TEXT NOT NULL,
    fingerprint TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reuse_keys_key ON reuse_keys(kb, key);
CREATE TABLE IF NOT EXISTS reuses (
    question_id TEXT PRIMARY KEY REFERENCES questions(id),
    source_id TEXT NOT NULL REFERENCES questions(id)
);
CREATE TABLE IF NOT EXISTS reuse_stops (
    source_id TEXT PRIMARY KEY REFERENCES questions(id),
    reviewer TEXT NOT NULL,
    note TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_events_question ON audit_events(question_id, id);
CREATE TRIGGER IF NOT EXISTS audit_events_no_update BEFORE UPDATE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_events_no_delete BEFORE DELETE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
"""


class ReviewError(ValueError):
    """A review the record's state does not allow."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # --- writes ------------------------------------------------------------

    def create_question(self, question_redacted: str, flags: list[str]) -> str:
        qid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute(
                "INSERT INTO questions (id, created_at, question_redacted, flags, status) VALUES (?, ?, ?, ?, ?)",
                (qid, now(), question_redacted, json.dumps(flags), "screening"),
            )
        return qid

    def event(self, question_id: str, kind: str, detail: dict[str, Any] | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                (question_id, now(), kind, json.dumps(detail or {}, ensure_ascii=False)),
            )

    def save_record(self, question_id: str, retrieval: list[dict[str, Any]], data: list[dict[str, Any]],
                    draft: list[dict[str, Any]], check: dict[str, Any], status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"bad status {status!r}")
        dump = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
        with self._conn() as c:
            c.execute(
                'INSERT OR REPLACE INTO records (question_id, retrieval, data, draft, "check") VALUES (?, ?, ?, ?, ?)',
                (question_id, dump(retrieval), dump(data), dump(draft), dump(check)),
            )
            c.execute("UPDATE questions SET status = ? WHERE id = ?", (status, question_id))

    def review(self, question_id: str, decision: str, reviewer: str, note: str = "") -> None:
        """Record a reviewer's decision. Approve needs status awaiting_review;
        a held answer can only be rejected; a decided answer cannot be
        reviewed again."""
        if decision not in ("approve", "reject"):
            raise ReviewError("decision must be approve or reject")
        if not reviewer.strip():
            raise ReviewError("reviewer is required")
        at = now()
        with self._conn() as c:
            row = c.execute("SELECT status FROM questions WHERE id = ?", (question_id,)).fetchone()
            if row is None:
                raise KeyError(question_id)
            status = row["status"]
            if decision == "approve" and status != "awaiting_review":
                raise ReviewError(f"only an answer awaiting review can be approved (status is {status})")
            if decision == "reject" and status not in ("awaiting_review", "held"):
                raise ReviewError(f"this answer cannot be rejected (status is {status})")
            new = "approved" if decision == "approve" else "rejected"
            # The status guard in the WHERE clause makes a concurrent second review a no-op.
            cur = c.execute("UPDATE questions SET status = ? WHERE id = ? AND status = ?", (new, question_id, status))
            if cur.rowcount != 1:
                raise ReviewError("the answer changed while it was being reviewed")
            c.execute("INSERT INTO reviews (question_id, decision, reviewer, note, at) VALUES (?, ?, ?, ?, ?)",
                      (question_id, decision, reviewer.strip(), note, at))
            detail = {"reviewer": reviewer.strip(), "note": note, "from_status": status}
            c.execute("INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                      (question_id, at, "approved" if decision == "approve" else "rejected",
                       json.dumps(detail, ensure_ascii=False)))
            if decision == "approve":
                c.execute("INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                          (question_id, now(), "delivered", json.dumps({"reviewer": reviewer.strip()})))

    def mark_reusable(self, question_id: str, kb: str, key: str, language: str, fingerprint: str) -> None:
        """Note that this answer may be reused once a reviewer approves it."""
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO reuse_keys (question_id, kb, key, language, fingerprint) "
                      "VALUES (?, ?, ?, ?, ?)", (question_id, kb, key, language, fingerprint))

    def reusable(self, kb: str, key: str) -> dict[str, Any] | None:
        """The newest reviewed answer with this key in this knowledge base, by
        review time, with its decision and whether its reuse was stopped; or
        None when no answer with this key has been reviewed."""
        with self._conn() as c:
            row = c.execute(
                "SELECT k.question_id, k.language, k.fingerprint, r.decision, r.reviewer, r.at, "
                "s.source_id IS NOT NULL AS stopped FROM reuse_keys k "
                "JOIN reviews r ON r.question_id = k.question_id "
                "LEFT JOIN reuse_stops s ON s.source_id = k.question_id "
                "WHERE k.kb = ? AND k.key = ? ORDER BY r.at DESC, r.rowid DESC LIMIT 1", (kb, key)).fetchone()
        if row is None:
            return None
        decision = row["decision"]
        if decision == "approve":
            # A later rejection of the same question counts too, even when that
            # answer was never recorded for reuse (drafted with reuse off, or not eligible).
            from dalil.reuse import key as reuse_key
            with self._conn() as c:
                later = c.execute("SELECT q.question_redacted FROM reviews r JOIN questions q ON q.id = r.question_id "
                                  "WHERE r.decision = 'reject' AND r.at > ?", (row["at"],)).fetchall()
            if any(reuse_key(r["question_redacted"]) == key for r in later):
                decision = "reject"
        return {"source_id": row["question_id"], "language": row["language"], "fingerprint": row["fingerprint"],
                "decision": decision, "reviewer": row["reviewer"], "approved_at": row["at"],
                "stopped": bool(row["stopped"])}

    def reuse(self, question_id: str, source: dict[str, Any], fingerprint: str) -> dict[str, Any]:
        """Answer question_id with the approved source's record, unchanged, in
        one write-locked transaction, and log the reuse and the delivery.
        Returns the copied record."""
        sid = source["source_id"]
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")  # a concurrent stop cannot land between the checks and the copy
            rec = c.execute('SELECT retrieval, data, draft, "check" FROM records WHERE question_id = ?',
                            (sid,)).fetchone()
            status = c.execute("SELECT status FROM questions WHERE id = ?", (sid,)).fetchone()
            if rec is None or status is None or status["status"] != "approved":
                raise ReviewError("the source answer is not an approved answer")
            # A reviewer may have stopped it since the lookup.
            if c.execute("SELECT 1 FROM reuse_stops WHERE source_id = ?", (sid,)).fetchone():
                raise ReviewError("reuse of the source answer was stopped")
            c.execute('INSERT INTO records (question_id, retrieval, data, draft, "check") VALUES (?, ?, ?, ?, ?)',
                      (question_id, rec["retrieval"], rec["data"], rec["draft"], rec["check"]))
            c.execute("UPDATE questions SET status = 'reused' WHERE id = ?", (question_id,))
            c.execute("INSERT INTO reuses (question_id, source_id) VALUES (?, ?)", (question_id, sid))
            detail = {"source_id": sid, "approved_by": source["reviewer"], "approved_at": source["approved_at"],
                      "match": "exact", "fingerprint_matched": True, "fingerprint": fingerprint,
                      "writer_ran": False, "checker_ran": False}
            c.execute("INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                      (question_id, now(), "reused", json.dumps(detail, ensure_ascii=False)))
            c.execute("INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                      (question_id, now(), "delivered", json.dumps({"reused_from": sid})))
        return {k: json.loads(rec[k]) for k in ("retrieval", "data", "draft", "check")}

    def stop_reuse(self, question_id: str, reviewer: str, note: str = "") -> str:
        """Stop reusing approved answers to this exact question. question_id is
        an approved answer or an answer reused from one. Every approval of the
        same question in the same knowledge base is stopped, so no older or
        newer copy takes over; an approval given later is reusable again.
        Returns the approved answer's id."""
        if not reviewer.strip():
            raise ReviewError("reviewer is required")
        at = now()
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")  # no approval lands between finding and stopping them
            row = c.execute("SELECT status FROM questions WHERE id = ?", (question_id,)).fetchone()
            if row is None:
                raise KeyError(question_id)
            src = c.execute("SELECT source_id FROM reuses WHERE question_id = ?", (question_id,)).fetchone()
            sid = src["source_id"] if src else question_id
            if not src and row["status"] != "approved":
                raise ReviewError(f"only an approved or reused answer can stop being reused (status is {row['status']})")
            k = c.execute("SELECT kb, key FROM reuse_keys WHERE question_id = ?", (sid,)).fetchone()
            if k is None:
                raise ReviewError("this answer is not one that can be reused")
            ids = [r["question_id"] for r in c.execute(
                "SELECT k.question_id FROM reuse_keys k JOIN questions q ON q.id = k.question_id "
                "LEFT JOIN reuse_stops s ON s.source_id = k.question_id "
                "WHERE k.kb = ? AND k.key = ? AND q.status = 'approved' AND s.source_id IS NULL",
                (k["kb"], k["key"])).fetchall()]
            if not ids:
                raise ReviewError("reuse of this answer is already stopped")
            for i in ids:
                c.execute("INSERT INTO reuse_stops (source_id, reviewer, note, at) VALUES (?, ?, ?, ?)",
                          (i, reviewer.strip(), note, at))
            detail = json.dumps({"source_id": sid, "reviewer": reviewer.strip(), "note": note,
                                 "asked_on": question_id, "approvals_stopped": sorted(ids)}, ensure_ascii=False)
            for qid in dict.fromkeys((sid, question_id)):
                c.execute("INSERT INTO audit_events (question_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                          (qid, at, "reuse_stopped", detail))
        return sid

    # --- reads -------------------------------------------------------------

    def get(self, question_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            q = c.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
            if q is None:
                return None
            rec = c.execute("SELECT * FROM records WHERE question_id = ?", (question_id,)).fetchone()
            rev = c.execute("SELECT * FROM reviews WHERE question_id = ?", (question_id,)).fetchone()
            events = c.execute("SELECT at, kind, detail FROM audit_events WHERE question_id = ? ORDER BY id",
                               (question_id,)).fetchall()
            src = c.execute("SELECT source_id FROM reuses WHERE question_id = ?", (question_id,)).fetchone()
            sid = src["source_id"] if src else question_id
            stop = c.execute("SELECT reviewer, note, at FROM reuse_stops WHERE source_id = ?", (sid,)).fetchone()
            reusable = c.execute("SELECT 1 FROM reuse_keys WHERE question_id = ?", (sid,)).fetchone() is not None
        load = lambda key, default: json.loads(rec[key]) if rec else default  # noqa: E731
        return {
            "id": q["id"],
            "question": q["question_redacted"],
            "flags": json.loads(q["flags"]),
            "status": q["status"],
            "created_at": q["created_at"],
            "retrieval": load("retrieval", []),
            "data": load("data", []),
            "draft": load("draft", []),
            "check": load("check", None),
            "review": ({"decision": rev["decision"], "reviewer": rev["reviewer"], "note": rev["note"], "at": rev["at"]}
                       if rev else None),
            "audit": [{"at": e["at"], "kind": e["kind"], "detail": json.loads(e["detail"])} for e in events],
            "reused_from": src["source_id"] if src else None,
            "reuse_stopped": {"reviewer": stop["reviewer"], "note": stop["note"], "at": stop["at"]} if stop else None,
            "reusable": reusable,
        }

    def list(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                'SELECT q.id, q.question_redacted, q.status, q.created_at, r."check" AS chk '
                "FROM questions q LEFT JOIN records r ON r.question_id = q.id "
                "ORDER BY q.created_at DESC, q.rowid DESC"
            ).fetchall()
        out = []
        for r in rows:
            check = json.loads(r["chk"]) if r["chk"] else None
            sentences = (check or {}).get("sentences") or []
            out.append({
                "id": r["id"], "question": r["question_redacted"], "status": r["status"],
                "created_at": r["created_at"],
                "verifier_status": check["status"] if check else None,
                "kept": sum(1 for s in sentences if s.get("kept")),
                "cut": sum(1 for s in sentences if not s.get("kept")),
            })
        return out

    def rejection_notes(self, limit: int = 50) -> list[dict[str, Any]]:
        """Recent rejections with the reviewer's note and the question, newest
        first, for a drafter to learn from."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT r.question_id, q.question_redacted, r.reviewer, r.note, r.at FROM reviews r "
                "JOIN questions q ON q.id = r.question_id WHERE r.decision = 'reject' AND r.note <> '' "
                "ORDER BY r.at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [{"question_id": r["question_id"], "question": r["question_redacted"], "reviewer": r["reviewer"],
                 "note": r["note"], "at": r["at"]} for r in rows]

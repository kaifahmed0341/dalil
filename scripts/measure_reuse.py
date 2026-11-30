"""Measure reuse of approved answers against the real writer, each run on a
new empty store with reuse on.

    DALIL_LLM_URL=... DALIL_EMBED_URL=... DALIL_OPEN_DATA=local \\
        .venv/bin/python scripts/measure_reuse.py --runs 5 --out build/reuse.json

Per run: the data-protection question in English and in Arabic approved and
asked again word for word (reused); the family-members answer approved, then
the parents question (not reused); the Emirates ID question approved, then
repeated (not reused: personal data); the resign question rejected, then
repeated (not reused); the UK base asked a UAE-approved question (not
reused); reuse of the English answer stopped, then asked again (normal path).
The UK pipeline shares the run's store so the knowledge-base check is what
stops the reuse, not a separate file. The review memory is off.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dalil import kb as kbmod  # noqa: E402
from dalil.draft import ExtractiveDrafter, FallbackDrafter, LLMDrafter  # noqa: E402
from dalil.pipeline import Pipeline  # noqa: E402
from dalil.store import Store  # noqa: E402

PDPL_EN = "Does the UAE data protection law cover how a government entity handles my personal data?"
PDPL_AR = "هل يشمل قانون حماية البيانات في الإمارات طريقة تعامل الجهات الحكومية مع بياناتي الشخصية؟"
FAMILY = "Can a Golden Visa holder sponsor their family members?"
PARENTS = "Can a Golden Visa holder sponsor their parents?"
EID = "Is my visa still valid? My Emirates ID is 784-1990-1234567-1."
RESIGN = "How much notice do I have to give to resign?"


def pipeline(profile_id: str, store: Store) -> Pipeline:
    p = kbmod.load(profile_id)
    drafter = FallbackDrafter(LLMDrafter(audience=p.audience, manifest=p.manifest, documents=p.documents),
                              ExtractiveDrafter())
    return Pipeline.from_profile(p, store=store, drafter=drafter, memory=None, reuse_approved=True)


def ask(p: Pipeline, q: str) -> dict:
    t = time.monotonic()
    rec = p.answer(q)
    secs = round(time.monotonic() - t, 2)
    got = p.store.get(rec.id) or {}
    skipped = next((e["detail"] for e in got.get("audit", []) if e["kind"] == "reuse_skipped"), None)
    reused = next((e["detail"] for e in got.get("audit", []) if e["kind"] == "reused"), None)
    return {"id": rec.id, "status": rec.status, "seconds": secs, "kinds": [e["kind"] for e in got.get("audit", [])],
            "why_not_reused": (skipped or {}).get("why"), "reused_event": reused,
            "line": (f"Approved earlier by {reused['approved_by']} on {reused['approved_at']}. Sources unchanged."
                     if reused else None),
            "kept": sum(1 for s in (rec.check or {}).get("sentences", []) if s.get("kept"))}


def approve_then_repeat(p: Pipeline, q: str, decision: str = "approve") -> dict:
    first = ask(p, q)
    out = {"first": first}
    if first["status"] != "awaiting_review":
        out["note"] = f"first answer was {first['status']}, so it could not be {decision}d"
        return out
    p.store.review(first["id"], decision, "Reviewer One", "" if decision == "approve" else "measured rejection")
    out["again"] = ask(p, q)
    if decision == "approve" and out["again"]["status"] == "reused":
        src, again = p.store.get(first["id"]), p.store.get(out["again"]["id"])
        out["identical_to_approved"] = src["check"] == again["check"] and src["draft"] == again["draft"]
    return out


def one_run(tmp: Path, n: int) -> dict:
    store = Store(tmp / f"run-{n}.db")
    uae = pipeline("uae", store)
    res: dict = {"pdpl_en": approve_then_repeat(uae, PDPL_EN), "pdpl_ar": approve_then_repeat(uae, PDPL_AR)}
    fam = ask(uae, FAMILY)
    if fam["status"] == "awaiting_review":
        store.review(fam["id"], "approve", "Reviewer One")
    res["family_then_parents"] = {"family": fam, "parents": ask(uae, PARENTS)}
    res["emirates_id"] = approve_then_repeat(uae, EID)
    res["resign_rejected"] = approve_then_repeat(uae, RESIGN, "reject")
    res["uk_asks_uae_approved"] = ask(pipeline("uk", store), PDPL_EN)
    src = res["pdpl_en"]["first"]["id"]
    if store.get(src)["status"] == "approved":
        store.stop_reuse(src, "Reviewer Two", "measured stop")
        res["after_stop"] = ask(uae, PDPL_EN)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in range(1, a.runs + 1):
            runs.append(one_run(Path(tmp), n))
            print(f"run {n} done", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

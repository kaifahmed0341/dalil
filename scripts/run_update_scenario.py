"""The HR sample's update scenario, end to end through the app's API.

    DALIL_EMBED_URL=http://127.0.0.1:8792/v1 DALIL_LLM_URL=http://127.0.0.1:8790/v1 \
        uv run python scripts/run_update_scenario.py [--extractive]

Copies kb/hr-sample/policies to build/scenario-kb/, so the committed files
never change, and builds a knowledge base from the copy the way the app does.
Then, through the same HTTP API the reviewer screen uses:

1. the question is asked and its answer cites the old number; a reviewer approves it;
2. one number in the policy file changes on disk;
3. the watcher's check (the background check the app runs) picks it up;
4. the same question now answers with the new number and cites the new sentence;
5. the answer approved before the change still opens the old text, marked as
   changed since.

Each step prints PASS or FAIL. Results go to build/scenario-kb/report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from dalil import kb as kbmod  # noqa: E402
from dalil.app import Library, build_knowledge_base, create_app, watch  # noqa: E402
from dalil.draft import ExtractiveDrafter  # noqa: E402

WORK = ROOT / "build" / "scenario-kb"


def kept_citations(rec: dict, doc_id: str) -> list[dict]:
    return [c for s in rec["check"]["sentences"] if s["kept"] for c in s["citations"] if c.get("doc_id") == doc_id]


def kept_text(rec: dict) -> str:
    return " ".join(s["text"] for s in rec["check"]["sentences"] if s["kept"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--extractive", action="store_true", help="draft without the model")
    args = ap.parse_args()
    spec = json.loads((ROOT / "kb" / "hr-sample" / "update-scenario.json").read_text("utf-8"))
    if WORK.exists():
        shutil.rmtree(WORK)
    # Its vector store goes in a temporary folder, removed at the end, never under build/vectors.
    vectors = Path(tempfile.mkdtemp(prefix="dalil-update-scenario-"))
    os.environ["DALIL_VECTOR_DIR"] = str(vectors)
    try:
        return run(args, spec)
    finally:
        from dalil import vectors as vstore
        root = str(vectors.resolve())
        with vstore._CLIENTS_LOCK:  # every client opened under the temporary root
            for key in [k for k in vstore._CLIENTS if k == root or k.startswith(root + os.sep)]:
                client = vstore._CLIENTS.pop(key)
                try:
                    client.clear_system_cache()
                except Exception:
                    pass
        shutil.rmtree(vectors, ignore_errors=True)


def run(args: argparse.Namespace, spec: dict) -> int:
    shutil.copytree(ROOT / "kb" / "hr-sample" / "policies", WORK / "policies")
    raw = json.loads((ROOT / "kb" / "hr-sample" / "profile.json").read_text("utf-8"))
    raw.update(id="hr-update-scenario", sources={"folder": "build/scenario-kb/policies"},
               manifest="build/scenario-kb/built/MANIFEST.csv", documents="build/scenario-kb/built/documents.jsonl",
               passages="build/scenario-kb/built/passages.jsonl", store="build/scenario-kb/built/dalil.db",
               corpus_dir="build/scenario-kb/built/files")
    profile = kbmod.parse(raw)

    def build(_id: str | None = None):
        kb = build_knowledge_base(profile)
        if args.extractive:
            kb.pipeline.drafter = ExtractiveDrafter()
        return kb

    lib = Library(build(), {profile.id: profile.summary()}, build=build)
    client = TestClient(create_app(None, library=lib, web_dir=None), base_url="http://127.0.0.1")
    steps: list[dict] = []

    def step(name: str, ok: bool, detail: str = "") -> None:
        steps.append({"step": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))

    def ask() -> dict:
        qid = client.post("/api/questions", json={"question": spec["question"]}).json()["id"]
        return client.get(f"/api/questions/{qid}").json()

    before, after = spec["before"], spec["after"]
    old_number, new_number = before.split()[0], after.split()[0]
    first = ask()
    cited = kept_citations(first, spec["doc_id"])
    step("1. the answer cites the policy and states the old number",
         bool(cited) and old_number in kept_text(first), f"status={first['status']}, {len(cited)} citation(s)")
    review = client.post(f"/api/questions/{first['id']}/review", json={"decision": "approve", "reviewer": "Scenario"})
    step("1. a reviewer approves it", review.status_code == 200, str(review.status_code))

    path = WORK / "policies" / spec["file"]
    path.write_text(path.read_text("utf-8").replace(before, after), encoding="utf-8")
    step("2. one number changes in the policy file", after in path.read_text("utf-8"))

    watch(lib, {profile.id: profile}, every=1, rounds=1, tick=0)
    updates = client.get("/api/knowledge-base/updates").json()["updates"]
    latest = updates[0] if updates else {}
    changed = [d for d in latest.get("documents", []) if d["doc_id"] == spec["doc_id"]]
    step("3. the background check picks up the change",
         latest.get("trigger") == "background check" and bool(changed) and changed[0]["change"] == "changed",
         f"passages -{changed[0]['passages_removed']} +{changed[0]['passages_added']}" if changed else "no update")

    second = ask()
    cited = kept_citations(second, spec["doc_id"])
    quotes = " ".join(c.get("quote", "") for c in cited)
    step("4. the same question answers with the new number and cites the new sentence",
         bool(cited) and new_number in kept_text(second) and old_number not in kept_text(second)
         and new_number in quotes, f"status={second['status']}")

    again = client.get(f"/api/questions/{first['id']}").json()
    old = kept_citations(again, spec["doc_id"])
    note = bool(old) and all(c.get("changed_since") for c in old)
    page = client.get(f"/api/documents/{spec['doc_id']}/pages/{old[0]['page']}",
                      params={"version": old[0]["version"]}).json() if old else {}
    step("5. the approved answer still shows the old text, marked as changed since",
         note and before in page.get("text", "") and again["status"] == "approved", f"status={again['status']}")

    passed = sum(s["pass"] for s in steps)
    (WORK / "report.json").write_text(json.dumps({"steps": steps, "first": first["id"], "second": second["id"]},
                                                 indent=2) + "\n", encoding="utf-8")
    print(f"summary: {passed}/{len(steps)} steps behaved as expected; evidence in {WORK.relative_to(ROOT)}")
    return 0 if passed == len(steps) else 1


if __name__ == "__main__":
    sys.exit(main())

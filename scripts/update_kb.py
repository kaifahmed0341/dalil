"""Check knowledge bases against their sources once, for a scheduler (cron, launchd).

    uv run python scripts/update_kb.py [KB_ID ...] [--app http://127.0.0.1:8787]

Without ids, every knowledge base under kb/ that names sources is checked.
With --app, the running app does the check through POST
/api/knowledge-base/refresh, so it swaps the new version in at once; this
works for the app's active knowledge base. Without --app the files and the
vector store under build/ are updated here, and a running app swaps the new
version in at its next check or refresh; until then it answers from the old
version, searching it in memory. With an app running, prefer --app. Prints one line per document that changed, was held or
could not be reached. Exit status 0 even when a source is unreachable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dalil import kb as kbmod  # noqa: E402
from dalil.updates import Updater  # noqa: E402


def show(kb_id: str, entry: dict) -> None:
    print(f"{kb_id}: {entry.get('status')}" + (f" ({entry['reason']})" if entry.get("reason") else ""))
    for d in entry.get("documents", []):
        counts = f", passages -{d.get('passages_removed', 0)} +{d.get('passages_added', 0)}" \
            if d["change"] in ("added", "changed", "removed") else ""
        print(f"  {d['change']}: {d['doc_id']}{counts}" + (f": {d['reason']}" if d.get("reason") else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--app", help="the running app's address, to check through it")
    args = ap.parse_args()
    if args.app:
        if args.ids:
            sys.exit("error: with --app the app checks its active knowledge base; give no ids")
        req = Request(args.app.rstrip("/") + "/api/knowledge-base/refresh", data=b"", method="POST")
        with urlopen(req, timeout=120) as r:
            out = json.loads(r.read().decode("utf-8"))
        show(out["knowledge_base"]["id"], out["update"])
        return
    ids = args.ids or kbmod.available()
    for kb_id in ids:
        profile = kbmod.load(kb_id)
        if profile.sources is None:
            if args.ids:
                print(f"{kb_id}: names no sources")
            continue
        show(kb_id, Updater(profile).check("scheduled check").entry)


if __name__ == "__main__":
    main()

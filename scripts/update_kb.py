"""Check knowledge bases against their sources once, for a scheduler (cron, launchd).

    uv run python scripts/update_kb.py [KB_ID ...] [--app http://127.0.0.1:8787]
    uv run python scripts/update_kb.py KB_ID --accept DOC_ID --reviewer NAME

Without ids, every knowledge base under kb/ that names sources is checked.
With --app, the running app does the check through POST
/api/knowledge-base/refresh, so it swaps the new version in at once; this
works for the app's active knowledge base. Without --app the files and the
vector store under build/ are updated here, and a running app swaps the new
version in at its next check or refresh. Until then it answers from its old
passages, and its vector search may already read the updated store, so with
an app running, use --app. Prints one line per document that changed, was held or
could not be reached. Exit status 0 even when a source is unreachable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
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
    ap.add_argument("--accept", metavar="DOC_ID", help="apply the version of this document that is held now")
    ap.add_argument("--reviewer", help="who accepts it, recorded with the update (needed with --accept)")
    args = ap.parse_args()
    if args.accept:
        if len(args.ids) != 1 or not args.reviewer:
            sys.exit("error: --accept needs one knowledge-base id and --reviewer")
        profile = kbmod.load(args.ids[0])
        held = {h["doc_id"]: h for h in Updater(profile).held()}.get(args.accept)
        if not held:
            sys.exit(f"error: no held version of {args.accept} in {profile.id}")
        print(f"{args.accept}: held because {held['reason']}; applying version {held['sha'][:12]}")
        try:
            show(profile.id, Updater(profile).accept(args.accept, held["sha"], args.reviewer).entry)
        except (ValueError, TimeoutError) as e:
            sys.exit(f"error: {e}")
        return
    if args.app:
        if args.ids:
            sys.exit("error: with --app the app checks its active knowledge base; give no ids")
        req = Request(args.app.rstrip("/") + "/api/knowledge-base/refresh", data=b"", method="POST")
        try:
            with urlopen(req, timeout=120) as r:
                out = json.loads(r.read().decode("utf-8"))
        except HTTPError as e:
            sys.exit(f"error: the app answered {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}")
        except (URLError, OSError, ValueError) as e:
            sys.exit(f"error: no app answers at {args.app} ({getattr(e, 'reason', e)})")
        show(out["knowledge_base"]["id"], out["update"])
        return
    ids = args.ids or kbmod.available()
    failed = 0
    for kb_id in ids:
        try:  # one knowledge base failing never stops the others
            profile = kbmod.load(kb_id)
            if profile.sources is None:
                if args.ids:
                    print(f"{kb_id}: names no sources")
                continue
            show(kb_id, Updater(profile).check("scheduled check").entry)
        except Exception as e:
            failed += 1
            print(f"{kb_id}: failed ({type(e).__name__}: {e})")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Create a knowledge base from the sources an administrator names, in one command.

    uv run python scripts/new_kb.py --name "Clinic patient leaflets" --folder /path/to/leaflets \
        [--urls addresses.txt] [--id clinic-leaflets] [--country "Example Clinic"] \
        [--audience "patients of the clinic"] [--check-every-minutes 60] [--no-build]

Writes kb/<id>/profile.json naming the sources (a folder of .md, .txt, .html
and .pdf files, a file of web addresses one per line, or both), then builds the
knowledge base from them, as the running app would on its first load. Dalil
reads only the sources listed here; it never follows links or adds sources by
itself. Refuses to overwrite a knowledge base that already exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dalil import kb as kbmod  # noqa: E402


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32].strip("-")
    return s if s and s[0].isalpha() else f"kb-{s}".strip("-")[:32]


def create(name: str, folder: Path | None = None, urls: Path | None = None, kb_id: str | None = None,
           country: str = "", audience: str = "", check_every_minutes: float | None = None,
           kb_root: Path = kbmod.KB_ROOT) -> Path:
    """Write kb/<id>/profile.json and return its path. Raises FileExistsError or ValueError."""
    kb_id = kb_id or slug(name)
    if not kbmod._ID.match(kb_id):
        raise ValueError(f"not a usable id: {kb_id!r}; use lower-case letters, digits and dashes")
    target = kb_root / kb_id
    if target.exists():
        raise FileExistsError(f"knowledge base {kb_id!r} already exists at {target}; choose another --id")
    if folder is None and urls is None:
        raise ValueError("name a --folder, a --urls file, or both")
    sources: dict = {}
    if folder is not None:
        folder = folder.expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"no such folder: {folder}")
        sources["folder"] = (folder.relative_to(kbmod.REPO_ROOT).as_posix()
                             if folder.is_relative_to(kbmod.REPO_ROOT) else str(folder))
    if urls is not None:
        lines = [line.split("#", 1)[0].strip() for line in urls.read_text(encoding="utf-8").splitlines()]
        sources["urls"] = [u for u in lines if u]
    if check_every_minutes:
        sources["check_every_minutes"] = check_every_minutes
    profile = {
        "id": kb_id, "name": name, "country": country or name, "audience": audience or "the people it serves",
        "ask_label": f"Ask about {name}",
        "description": f"Built and kept current by Dalil from the sources an administrator listed for {name}.",
        "sources": sources, "open_data": None, "review_memory": False, "screener": {},
    }
    kbmod.parse(profile)  # the same checks as at load time, before anything is written
    target.mkdir(parents=True)
    path = target / "profile.json"
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--urls", type=Path, help="a file of web addresses, one per line")
    ap.add_argument("--id", dest="kb_id")
    ap.add_argument("--country", default="")
    ap.add_argument("--audience", default="")
    ap.add_argument("--check-every-minutes", type=float)
    ap.add_argument("--no-build", action="store_true", help="write the profile only; the app builds it on load")
    args = ap.parse_args()
    try:
        path = create(args.name, args.folder, args.urls, args.kb_id, args.country, args.audience,
                      args.check_every_minutes)
    except (FileExistsError, ValueError, OSError, kbmod.ProfileError) as e:
        sys.exit(f"error: {e}")
    print(f"wrote {path.relative_to(ROOT)}")
    if args.no_build:
        return
    from dalil.updates import Updater
    profile = kbmod.load(path.parent.name)
    result = Updater(profile).check("new knowledge base")
    added = sum(1 for d in result.entry["documents"] if d["change"] == "added")
    problems = [d for d in result.entry["documents"] if d["change"] in ("held", "unreachable")]
    print(f"built {profile.id}: {added} documents, {sum(1 for _ in open(profile.passages, encoding='utf-8'))} passages"
          if Path(profile.passages).is_file() else f"{profile.id}: nothing built")
    for d in problems:
        print(f"  {d['change']}: {d['doc_id']}: {d.get('reason', '')}")


if __name__ == "__main__":
    main()

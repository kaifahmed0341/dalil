"""Knowledge-base profiles: everything that makes Dalil answer for one
country's services, in one folder, chosen by one setting.

A profile is kb/<id>/profile.json:

    {"id": "uk", "name": "UK government services (GOV.UK)", "country": "United Kingdom",
     "audience": "people in the UK",
     "manifest": "kb/uk/MANIFEST.csv",
     "documents": "kb/uk/index/documents.jsonl",
     "passages": "kb/uk/index/passages.jsonl",
     "corpus_dir": "build/kb/uk/corpus",
     "store": "build/kb/uk/dalil.db",
     "open_data": null,
     "review_memory": false,
     "screener": {"id_formats": [...], "refusal_text": "...", "refusal_follow_up": "...",
                  "personal_data_caveat": "...", "ask_for_detail": "..."},
     "licence": "...", "attribution": "..."}

Paths are relative to the repository root. corpus_dir null means
$DALIL_CORPUS_DIR, else ./corpus. open_data is null for none, or
{"dir": "data/open", "rules": true}: the folder the local database loads and
whether the fixed open-data rules in dalil/opendata.py apply. A screener with
no id_formats keeps the UAE formats in dalil/safety.py, and each text left
out keeps the UAE wording.

DALIL_KB picks the profile at start (default "uae"). The reviewer screen can
switch between profiles while the app runs; see dalil/app.py.

A profile can instead name its sources, the documents an administrator trusts,
and Dalil builds and updates the knowledge base from them (dalil/updates.py):

    {"id": "hr-sample", "name": "Company HR policies (sample)", "country": "Example Company",
     "audience": "employees of an example company",
     "sources": {"folder": "kb/hr-sample/policies", "urls": ["https://..."], "check_every_seconds": 5}}

"folder" is a folder of .md, .txt, .html and .pdf files; "urls" lists web
addresses, or names a file of them, one per line. Dalil reads only these and
never follows links. With sources, manifest, documents, passages and store
default to files under build/kb/<id>/, written by the updater.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from dalil import safety

REPO_ROOT = Path(__file__).resolve().parent.parent
KB_ROOT = REPO_ROOT / "kb"
DEFAULT_KB = "uae"
_ID = re.compile(r"^[a-z][a-z0-9-]{0,31}$")


class ProfileError(ValueError):
    """A profile is missing, or its file is not usable."""


@dataclass(frozen=True)
class Sources:
    """Where a knowledge base's documents come from, as an administrator named them."""

    folder: Path | None = None
    urls: tuple[str, ...] = ()
    check_every_seconds: int | None = None

    def summary(self) -> dict[str, Any]:
        folder = None
        if self.folder:
            folder = (self.folder.relative_to(REPO_ROOT).as_posix() if self.folder.is_relative_to(REPO_ROOT)
                      else str(self.folder))
        return {"folder": folder,
                "urls": len(self.urls), "check_every_seconds": self.check_every_seconds}


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    country: str
    audience: str
    manifest: Path
    documents: Path
    passages: Path
    corpus_dir: Path | None
    store: Path
    open_data_dir: Path | None
    open_data_rules: bool
    review_memory: bool
    screener: safety.Screener = field(default_factory=safety.Screener)
    description: str = ""
    licence: str = ""
    attribution: str = ""
    # The ask box's label and example question on the reviewer screen.
    ask_label: str = ""
    example_question: str = ""
    sources: Sources | None = None

    @property
    def build_dir(self) -> Path:
        """Where the updater keeps this knowledge base's files: the passages
        file's folder, build/kb/<id>/ by default."""
        return Path(self.passages).parent

    @property
    def labels(self) -> dict[str, str]:
        return {k: v for k, v in (("ask_label", self.ask_label), ("example_question", self.example_question)) if v}

    def summary(self, documents: int | None = None, passages: int | None = None) -> dict[str, Any]:
        """What the health endpoint and the screen show."""
        return {"id": self.id, "name": self.name, "country": self.country,
                "documents": documents, "passages": passages, **self.labels}


def _path(value: Any, what: str, profile_id: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ProfileError(f"{profile_id}: {what} must be a path inside the repository, not {value!r}")
    return REPO_ROOT / value


def _urls(value: Any, pid: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):  # a file of addresses, one per line; # starts a comment
        path = _path(value, "sources.urls", pid)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as e:
            raise ProfileError(f"{pid}: sources.urls: {e}") from None
        value = [line.split("#", 1)[0].strip() for line in lines]
    if not isinstance(value, list):
        raise ProfileError(f"{pid}: sources.urls must be a list of addresses or a file of them")
    urls = tuple(u for u in (str(x).strip() for x in value) if u)
    for u in urls:
        if not re.match(r"^https?://[^\s/]+", u):
            raise ProfileError(f"{pid}: sources.urls: not a web address: {u!r}")
    return urls


def _sources(raw: Any, pid: str) -> Sources | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProfileError(f"{pid}: sources must be {{\"folder\": ..., \"urls\": ..., \"check_every_minutes\": ...}}")
    # The folder may be anywhere an administrator keeps the documents: an
    # absolute path, or a path inside the repository.
    value = raw.get("folder")
    if value and isinstance(value, str) and Path(value).expanduser().is_absolute():
        folder: Path | None = Path(value).expanduser()
    else:
        folder = _path(value, "sources.folder", pid) if value else None
    urls = _urls(raw.get("urls"), pid)
    if folder is None and not urls:
        raise ProfileError(f"{pid}: sources needs a folder, urls or both")
    minutes, seconds = raw.get("check_every_minutes"), raw.get("check_every_seconds")
    if minutes is not None and seconds is not None:
        raise ProfileError(f"{pid}: sources takes check_every_minutes or check_every_seconds, not both")
    for key, value in (("check_every_minutes", minutes), ("check_every_seconds", seconds)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
            raise ProfileError(f"{pid}: sources.{key} must be a positive number")
    every = seconds if seconds is not None else (minutes * 60 if minutes is not None else None)
    if every is not None and every < 1:
        raise ProfileError(f"{pid}: sources are checked at most once a second")
    return Sources(folder, urls, int(round(every)) if every is not None else None)


def parse(raw: Mapping[str, Any]) -> Profile:
    pid = raw.get("id")
    if not isinstance(pid, str) or not _ID.match(pid):
        raise ProfileError(f"profile id must be lower-case letters, digits and dashes: {pid!r}")
    sources = _sources(raw.get("sources"), pid)
    if sources is not None:  # the updater writes these under build/kb/<id>/
        built = f"build/kb/{pid}"
        raw = {"manifest": f"{built}/MANIFEST.csv", "documents": f"{built}/documents.jsonl",
               "passages": f"{built}/passages.jsonl", "store": f"{built}/dalil.db",
               "corpus_dir": f"{built}/files", **raw}
    for key in ("name", "country", "audience", "manifest", "documents", "passages", "store"):
        if not raw.get(key):
            raise ProfileError(f"{pid}: {key} is required")
    s = raw.get("screener") or {}
    try:
        redactions = safety.compile_redactions(s["id_formats"]) if s.get("id_formats") else tuple(safety._REDACTIONS)
    except (KeyError, re.error, ValueError) as e:
        raise ProfileError(f"{pid}: screener.id_formats: {e}") from None
    default = safety.Screener()
    screener = safety.Screener(
        redactions=redactions,
        refusal_text=s.get("refusal_text") or default.refusal_text,
        refusal_follow_up=s.get("refusal_follow_up") or default.refusal_follow_up,
        personal_data_caveat=s.get("personal_data_caveat") or default.personal_data_caveat,
        ask_for_detail=s.get("ask_for_detail") or default.ask_for_detail,
    )
    for text in screener.fixed_texts.values():
        if re.search(r"\d", text):
            raise ProfileError(f"{pid}: fixed sentences may not hold numbers: {text!r}")
    od = raw.get("open_data")
    if od is not None and not isinstance(od, dict):
        raise ProfileError(f"{pid}: open_data must be null or {{\"dir\": ..., \"rules\": ...}}")
    return Profile(
        id=pid, name=raw["name"], country=raw["country"], audience=raw["audience"],
        manifest=_path(raw["manifest"], "manifest", pid),
        documents=_path(raw["documents"], "documents", pid),
        passages=_path(raw["passages"], "passages", pid),
        corpus_dir=_path(raw["corpus_dir"], "corpus_dir", pid) if raw.get("corpus_dir") else None,
        store=_path(raw["store"], "store", pid),
        open_data_dir=_path(od["dir"], "open_data.dir", pid) if od else None,
        open_data_rules=bool(od and od.get("rules")),
        review_memory=bool(raw.get("review_memory")),
        screener=screener,
        description=raw.get("description", ""),
        licence=raw.get("licence", ""),
        attribution=raw.get("attribution", ""),
        ask_label=raw.get("ask_label", ""),
        example_question=raw.get("example_question", ""),
        sources=sources,
    )


def available(root: Path = KB_ROOT) -> list[str]:
    """Profile ids with a profile.json under kb/, sorted."""
    if not root.is_dir():
        return []
    return sorted(p.parent.name for p in root.glob("*/profile.json") if _ID.match(p.parent.name))


def load(profile_id: str, root: Path = KB_ROOT) -> Profile:
    if not isinstance(profile_id, str) or not _ID.match(profile_id):
        raise ProfileError(f"not a knowledge-base id: {profile_id!r}")
    path = root / profile_id / "profile.json"
    if not path.is_file():
        raise ProfileError(f"no knowledge base {profile_id!r}; have: {', '.join(available(root)) or 'none'}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ProfileError(f"{path}: not JSON ({e})") from None
    profile = parse(raw)
    if profile.id != profile_id:
        raise ProfileError(f"{path}: id {profile.id!r} does not match its folder")
    return profile


def active_id(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    return (environ.get("DALIL_KB") or DEFAULT_KB).strip().lower()


def count_documents(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())

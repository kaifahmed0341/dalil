"""Reuse of approved answers: a question a reviewer has already approved is
answered from that approval, word for word, and only new questions reach a
person. Off by default (DALIL_REUSE_APPROVED=1 turns it on).

The match is exact, never by meaning: the key is the screened question with
only case, width, spacing and a trailing question mark or full stop taken
out. A reuse also needs the same knowledge base, the same language, a
knowledge base unchanged since the approval (fingerprint), no personal data
removed from the question and no reviewer having stopped the reuse. The
checks themselves are in Pipeline._reuse and Store.reusable.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Mapping

ENV = "DALIL_REUSE_APPROVED"
LABEL_ON = "Review mode: approved answers are reused"
LABEL_OFF = "Review mode: every answer is reviewed"

_SPACE = re.compile(r"\s+")
# Question marks and full stops a question may end with: Latin, Arabic,
# Urdu-style and full-width forms.
_TRAILING = "?.؟۔？。"


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether reuse is on. Only an explicit yes turns it on."""
    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def key(question: str) -> str:
    """The exact-match key: NFKC, case folded, whitespace collapsed, trimmed,
    trailing question marks and full stops dropped. Nothing else changes, so
    two questions that differ by one word never share a key."""
    text = _SPACE.sub(" ", unicodedata.normalize("NFKC", question).casefold()).strip()
    while text and text[-1] in _TRAILING + " ":
        text = text[:-1]
    return text


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def documents_hash(manifest: Path | str | None, passages: Path | str | None) -> str:
    """A hash of the whole manifest (document hashes, titles, law details)
    and the passages file."""
    parts = []
    for name, f in (("manifest", manifest), ("passages", passages)):
        p = Path(f) if f else None
        parts.append(f"{name} {_sha(p.read_bytes()) if p and p.is_file() else 'none'}")
    return _sha("\n".join(parts).encode("utf-8"))


def open_data_hash(open_data_dir: Path | str | None) -> str:
    """A hash of every open-data file, hidden files aside."""
    d = Path(open_data_dir) if open_data_dir else None
    files: Iterable[Path] = sorted(x for x in d.rglob("*")
                                   if x.is_file() and not x.name.startswith(".")) if d and d.is_dir() else ()
    return _sha("\n".join(f"data {f.relative_to(d).as_posix()} {_sha(f.read_bytes())}" for f in files)
                .encode("utf-8"))


def combine(documents: str, open_data: str) -> str:
    return _sha(f"{documents}\n{open_data}".encode("utf-8"))


def fingerprint(manifest: Path | str | None, passages: Path | str | None,
                open_data_dir: Path | str | None) -> str:
    """One hash over the manifest, the passages file and every open-data
    file. Any change to any of them changes it."""
    return combine(documents_hash(manifest, passages), open_data_hash(open_data_dir))

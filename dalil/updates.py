"""Keep a knowledge base current from the sources its administrator named.

A profile's "sources" (dalil/kb.py) names a folder of files, a list of web
addresses, or both. Dalil reads only those: it never follows a link or picks a
source by itself. ``Updater.check`` compares every source document with the
version in use by SHA-256 and, for the documents that were added, changed or
removed, and only those:

1. extracts the text (dalil/corpus.py) and cuts passages (dalil/chunk.py);
2. holds a suspicious change instead of applying it: no text at all, text
   under half the previous length, or a web address answering anything but
   200. The old version stays in use and the hold is recorded;
3. writes the knowledge base's manifest, documents and passages under
   build/kb/<id>/, keeping every version of every document in versions/, so
   an answer approved earlier can still show the text it was approved on;
4. updates the vector store by passage id, upserting new and changed
   passages and deleting removed ones, never rebuilding the collection a
   running server holds. Only passage texts never embedded before go to the
   embedding server; the rest come from its cache. The store's freshness
   signature is set to the new passages', so a restart opens it as it is.

A web address that cannot be reached is recorded and skipped, never an error:
the demo runs with the network off. Every check that changes, holds or skips
something is appended to build/kb/<id>/updates.jsonl with when, what
triggered it, and per document its old and new fingerprint and how many
passages were removed and added; state.json keeps the last check and the last
change. Swapping the new knowledge base into the running app is dalil/app.py's
job; nothing here raises into a request.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dalil import chunk, corpus, lang

SUFFIXES = (".md", ".txt", ".html", ".htm", ".pdf")
FETCH_TIMEOUT = 10.0
MAX_BYTES = 20 * 1024 * 1024
LOCK_WAIT = 30.0
LOG_KEEP = 200
ENV_WATCH = "DALIL_KB_WATCH_SECONDS"


def watch_seconds(environ: dict[str, str] | None = None) -> int:
    """DALIL_KB_WATCH_SECONDS: how often the running app checks sources; 0 (the default) is off."""
    environ = os.environ if environ is None else environ
    try:
        return max(0, int(float(environ.get(ENV_WATCH) or 0)))
    except (ValueError, OverflowError):  # "soon", "inf", "nan": off
        return 0


def swap_failure(detail: str = "") -> str:
    """The one wording for an update on disk that could not be swapped in, so a
    repeated failure is recognised and logged once."""
    return ("the update is on disk but could not be swapped in" + (f" ({detail})" if detail else "")
            + "; the old version stays in use and the next check tries again")


def now_utc() -> str:
    """UTC to the millisecond, so two updates in one second still read as two changes."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Reading the sources


@dataclass
class SourceDoc:
    doc_id: str
    file: str  # the file name under build/kb/<id>/files/
    origin: str  # "folder" or "url"
    source_url: str = ""
    data: bytes | None = None
    title: str = ""
    problem: str = ""  # why it could not be read: unreachable, or a status other than 200
    unreachable: bool = False

    @property
    def sha(self) -> str:
        return sha256(self.data) if self.data is not None else ""


def _title(name: str, data: bytes, fallback: bool = True) -> str:
    text = data[:4000].decode("utf-8", "ignore")
    if name.endswith(".md"):
        m = re.search(r"(?m)^#\s+(.+?)\s*#*\s*$", text)
        if m:
            return m.group(1).strip()
    if name.endswith((".html", ".htm")):
        m = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
        if m and m.group(1).strip():
            return " ".join(m.group(1).split())
    return Path(name).stem.replace("-", " ").replace("_", " ").strip().capitalize() if fallback else ""


def folder_doc(name: str) -> tuple[str, str]:
    """(document id, stored file name) for a file in a sources folder. A name
    with no ASCII letter or digit, such as an Arabic one, gets a stable id from
    a short hash of the name, and is stored under that id."""
    try:
        return corpus.doc_id(name), name
    except corpus.CorpusError:
        did = "file-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
        return did, did + Path(name).suffix.lower()


def scan_folder(folder: Path) -> list[SourceDoc]:
    """Every readable source file directly in `folder`; hidden files and other types aside."""
    out = []
    if not folder.is_dir():
        return out
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in SUFFIXES:
            continue
        did, stored = folder_doc(path.name)
        try:
            data = path.read_bytes()
        except OSError as e:  # one unreadable file is held; the others are still checked
            out.append(SourceDoc(did, stored, "folder", problem=f"the file cannot be read ({type(e).__name__})"))
            continue
        out.append(SourceDoc(did, stored, "folder", data=data, title=_title(path.name, data)))
    return out


def url_doc_id(url: str) -> str:
    parts = urlsplit(url)
    full = re.sub(r"[^a-z0-9]+", "-", f"{parts.netloc}{parts.path}".lower()).strip("-")
    slug = full[:70].strip("-")
    if len(full) > 70:  # two long addresses sharing their start are two documents
        slug = full[:60].strip("-") + "-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    elif parts.query:  # two addresses differing only in their query are two documents
        slug += "-" + hashlib.sha256(parts.query.encode("utf-8")).hexdigest()[:8]
    return f"web-{slug or 'page'}"


class _NoRedirect(HTTPRedirectHandler):
    """A redirect is not the page that was listed: urllib raises it as HTTPError instead."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_OPENER = build_opener(_NoRedirect)


def urlopen(req: Request, timeout: float = FETCH_TIMEOUT) -> Any:
    return _OPENER.open(req, timeout=timeout)


_EXT = {"text/html": ".html", "application/xhtml+xml": ".html", "text/plain": ".txt", "text/markdown": ".md",
        "application/pdf": ".pdf"}


def fetch_url(url: str, timeout: float = FETCH_TIMEOUT) -> SourceDoc:
    """One web address. Unreachable or not 200 comes back with `problem` set, never raised."""
    did = url_doc_id(url)
    req = Request(url, headers={"User-Agent": "Dalil knowledge-base updater"})
    try:
        with urlopen(req, timeout=timeout) as r:
            status = getattr(r, "status", 200)
            ctype = (r.headers.get_content_type() or "text/html").lower()
            data = r.read(MAX_BYTES + 1)
    except HTTPError as e:
        if 300 <= e.code < 400:
            where = (e.headers.get("Location") if e.headers else "") or "another address"
            return SourceDoc(did, f"{did}.html", "url", url,
                             problem=f"the address redirects ({e.code}) to {where}")
        return SourceDoc(did, f"{did}.html", "url", url, problem=f"the address answered {e.code}")
    except (URLError, OSError, ValueError) as e:
        reason = getattr(e, "reason", e)
        return SourceDoc(did, f"{did}.html", "url", url, problem=f"unreachable ({reason})", unreachable=True)
    except Exception as e:  # a broken reply (http.client.IncompleteRead, BadStatusLine): held, not raised
        return SourceDoc(did, f"{did}.html", "url", url, problem=f"the reply could not be read ({type(e).__name__})")
    ext = _EXT.get(ctype, ".html")
    if status != 200:
        return SourceDoc(did, f"{did}{ext}", "url", url, problem=f"the address answered {status}")
    if len(data) > MAX_BYTES:
        return SourceDoc(did, f"{did}{ext}", "url", url, problem="the page is larger than 20 MB")
    return SourceDoc(did, f"{did}{ext}", "url", url, data=data, title=_title(f"x{ext}", data, fallback=False) or url)


# --------------------------------------------------------------------------
# Files


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, (path.stat().st_mode & 0o777) if path.exists() else 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _jsonl(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _manifest_text(rows: list[dict[str, str]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(corpus.MANIFEST_FIELDS), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


class _Lock:
    """An exclusive lock on a file, waited for at most `wait` seconds."""

    def __init__(self, path: Path, wait: float):
        self.path, self.wait = path, wait

    def __enter__(self) -> "_Lock":
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "w")
        deadline = time.monotonic() + self.wait
        while True:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    self.fh.close()
                    raise TimeoutError(f"another update of {self.path.parent.name} is running") from None
                time.sleep(0.1)

    def __exit__(self, *exc: Any) -> None:
        import fcntl

        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


# --------------------------------------------------------------------------
# The updater


@dataclass
class Change:
    doc_id: str
    title: str
    change: str  # added, changed, removed, held, unreachable
    old_sha: str = ""
    new_sha: str = ""
    passages_removed: int = 0
    passages_added: int = 0
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in ("", None) or k in ("old_sha", "new_sha")}


@dataclass
class CheckResult:
    entry: dict[str, Any]
    applied: bool = False
    changes: list[Change] = field(default_factory=list)


class Updater:
    """Checks one knowledge base's sources and applies what changed. Safe to run
    from the app's watcher, the refresh endpoint and scripts/update_kb.py at
    once: one check runs at a time per knowledge base."""

    def __init__(self, profile: Any, fetch: Callable[[str], SourceDoc] = fetch_url,
                 retriever_factory: Callable[[Path], Any] | None = None,
                 before_vectors: Callable[[], None] | None = None):
        if profile.sources is None:
            raise ValueError(f"knowledge base {profile.id} names no sources")
        self.profile = profile
        self.fetch = fetch
        self.retriever_factory = retriever_factory
        # Called just before the vector store changes in place, so a running
        # app can move its current version's search to memory first.
        self.before_vectors = before_vectors
        # Called once the new files are written, before the update is reported:
        # the running app builds and swaps in the new version, True when it did.
        self.on_applied: Callable[[], bool] | None = None
        self.dir = profile.build_dir
        self.files = Path(profile.corpus_dir) if profile.corpus_dir else self.dir / "files"
        self.versions = self.dir / "versions"
        self.log_path = self.dir / "updates.jsonl"
        self.state_path = self.dir / "state.json"

    # ---- state the screen reads

    def state(self) -> dict[str, Any]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def log(self, limit: int = 20) -> list[dict[str, Any]]:
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return list(reversed(out))

    def documents(self) -> list[dict[str, Any]]:
        """Each document in use: id, title, fingerprint, where it came from and when it last changed."""
        changed = self.state().get("documents", {})
        try:
            rows = corpus.load_manifest(self.profile.manifest)
        except corpus.CorpusError:
            return []
        return [{"doc_id": corpus.doc_id(r["file"]), "title": r["title"], "sha256": r["sha256"],
                 "source_url": r["source_url"] or None,
                 "last_changed": changed.get(corpus.doc_id(r["file"]), r["retrieved_utc"])} for r in rows]

    def version(self, doc_id: str, sha: str) -> dict[str, Any] | None:
        """A document as it was at one fingerprint, if that version was kept."""
        if not re.fullmatch(r"[0-9a-f]{64}", sha or "") or not re.fullmatch(r"[a-z0-9-]+", doc_id or ""):
            return None
        path = self.versions / doc_id / f"{sha}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _record_state(self, state: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.state_path, json.dumps(state, ensure_ascii=False, indent=1))

    def _record(self, entry: dict[str, Any], state: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        lines = [*lines, json.dumps(entry, ensure_ascii=False)][-LOG_KEEP:]
        _write_atomic(self.log_path, "\n".join(lines) + "\n")
        _write_atomic(self.state_path, json.dumps(state, ensure_ascii=False, indent=1))

    # ---- the check

    def sources(self) -> list[SourceDoc]:
        src = self.profile.sources
        docs = scan_folder(src.folder) if src.folder else []
        for url in src.urls:
            try:
                docs.append(self.fetch(url))
            except Exception as e:  # a fetch function that raises: held, the rest still checked
                did = url_doc_id(url)
                docs.append(SourceDoc(did, f"{did}.html", "url", url,
                                      problem=f"the address could not be read ({type(e).__name__})"))
        return docs

    def check(self, trigger: str) -> CheckResult:
        """Compare the sources with the version in use and apply what changed.
        Raises TimeoutError only when another check holds the lock too long."""
        with _Lock(self.dir / ".update.lock", LOCK_WAIT):
            return self._check(trigger)

    def folder_changed(self, versions: dict[str, str]) -> bool:
        """Whether the source folder differs from `versions` (doc_id -> SHA-256 of
        the version in use): a file added, removed or changed. Reads only the
        folder's files, never the network, so it is cheap enough to ask per question."""
        folder = self.profile.sources.folder
        if folder is None or not folder.is_dir():
            return False
        now = {d.doc_id: d.sha for d in scan_folder(folder) if not d.problem}
        in_use = {d: sha for d, sha in versions.items() if not d.startswith("web-")}
        return now != in_use

    def held(self) -> list[dict[str, Any]]:
        """Documents whose new version was held, with the fingerprint and reason shown."""
        return [{"doc_id": d, **h} for d, h in sorted((self.state().get("held") or {}).items())]

    def accept(self, doc_id: str, sha: str, reviewer: str) -> CheckResult:
        """Apply exactly the held version `sha` of one document, on a person's
        word. Raises ValueError when that version is not the one held now."""
        with _Lock(self.dir / ".update.lock", LOCK_WAIT):
            held = (self.state().get("held") or {}).get(doc_id)
            if not held or held.get("sha") != sha:
                raise ValueError("that version is not held now; check the sources again and look at what is held")
            return self._check(f"accepted by {reviewer}", accept=(doc_id, sha, reviewer))

    def _current(self) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        rows: dict[str, dict[str, str]] = {}
        docs: dict[str, dict[str, Any]] = {}
        passages: list[dict[str, Any]] = []
        if Path(self.profile.manifest).is_file():
            rows = {corpus.doc_id(r["file"]): r for r in corpus.load_manifest(self.profile.manifest)}
        if Path(self.profile.documents).is_file():
            docs = {d["doc_id"]: d for d in chunk.read_jsonl(self.profile.documents)}
        if Path(self.profile.passages).is_file():
            passages = chunk.read_jsonl(self.profile.passages)
        return rows, docs, passages

    def _extract(self, src: SourceDoc) -> dict[str, Any]:
        row = {"file": src.file, "title": src.title or src.doc_id, "publisher": self.profile.name,
               "source_url": src.source_url, "retrieved_utc": now_utc(), "sha256": src.sha,
               "language": "en", "topic": "", "licence_note": ""}
        with tempfile.TemporaryDirectory(dir=self.dir, prefix=".incoming-") as tmp:
            (Path(tmp) / src.file).write_bytes(src.data or b"")
            record = corpus.extract_document(row, tmp)
            text = "\n".join(p["text"] for p in record["pages"])
            language = lang.language(text) if text.strip() else "en"
            if language == "ar" and record["kind"] == "pdf":  # Arabic PDF lines need their reading order back
                row["language"] = "ar"
                record = corpus.extract_document(row, tmp)
        record["language"] = row["language"] = language
        return {"row": row, "record": record}

    def _check(self, trigger: str, accept: tuple[str, str, str] | None = None) -> CheckResult:
        self.dir.mkdir(parents=True, exist_ok=True)
        at = now_utc()
        rows, docs, old_passages = self._current()
        state = self.state()
        held_before: dict[str, dict[str, Any]] = dict(state.get("held") or {})
        held_now: dict[str, dict[str, Any]] = {}
        changes: list[Change] = []
        accepted: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        sources = self.sources()
        if accept is not None:  # one document, exactly the version that was shown
            sources = [s for s in sources if s.doc_id == accept[0]]
            if not sources or sources[0].problem or sources[0].sha != accept[1]:
                raise ValueError("the document has changed since it was held; check the sources again")
        counts: dict[str, int] = {}
        for src in sources:
            counts[src.doc_id] = counts.get(src.doc_id, 0) + 1
        folder = self.profile.sources.folder
        if folder is not None and not folder.is_dir():
            # A folder that is missing or not mounted: keep its documents, do not remove them.
            changes.append(Change("*folder*", str(folder), "held", reason=f"the folder {folder} cannot be read"))
            seen.update(d for d, row in rows.items() if not row.get("source_url"))
        for src in sources:
            seen.add(src.doc_id)
            if counts[src.doc_id] > 1:
                old = rows.get(src.doc_id)
                changes.append(Change(src.doc_id, src.title or src.doc_id, "held", (old or {}).get("sha256", ""),
                                      reason=f"{counts[src.doc_id]} sources give the same document id {src.doc_id!r}; "
                                             "rename one of them"))
                counts[src.doc_id] = -1  # held once, not once per copy
                continue
            if counts[src.doc_id] < 0:
                continue
            old = rows.get(src.doc_id)
            title = src.title or (old or {}).get("title") or src.doc_id
            if src.problem:
                changes.append(Change(src.doc_id, title, "unreachable" if src.unreachable else "held",
                                      (old or {}).get("sha256", ""), "", reason=src.problem))
                continue
            if old and old["sha256"] == src.sha and src.doc_id in docs:
                continue
            accepting = accept is not None and src.doc_id == accept[0]
            prior = held_before.get(src.doc_id)
            if not accepting and prior and prior.get("sha") == src.sha:
                # The same held version again: not extracted again, still held.
                held_now[src.doc_id] = prior
                changes.append(Change(src.doc_id, title, "held", (old or {}).get("sha256", ""), src.sha,
                                      reason=prior.get("reason", "")))
                continue
            try:
                new = self._extract(src)
            except corpus.CorpusError as e:
                changes.append(Change(src.doc_id, title, "held", (old or {}).get("sha256", ""), src.sha,
                                      reason=f"the text could not be read ({e})"))
                continue
            chars = new["record"]["char_count"]
            before = docs.get(src.doc_id, {}).get("char_count") or 0
            if not chars or not "".join(p["text"] for p in new["record"]["pages"]).strip():
                reason = "the new version has no text"
            elif before and chars < before / 2:
                reason = f"the new version has {chars:,} characters, under half the previous {before:,}"
            else:
                reason = ""
            if reason and not accepting:
                held_now[src.doc_id] = {"sha": src.sha, "reason": reason, "title": title, "at": at}
                changes.append(Change(src.doc_id, title, "held", (old or {}).get("sha256", ""), src.sha, reason=reason))
                continue
            accepted[src.doc_id] = {**new, "data": src.data, "old_sha": (old or {}).get("sha256", "")}
        # A source that could not be read is kept, not removed.
        kept_unread = {c.doc_id for c in changes if c.change in ("unreachable", "held")}
        removed = [] if accept is not None else [d for d in rows if d not in seen and d not in kept_unread]
        folder_rows = {d for d, row in rows.items() if not row.get("source_url")}
        if (folder_rows and folder_rows <= set(removed)
                and not any(not accepted[d]["row"]["source_url"] for d in accepted)):
            # An empty folder, an unmounted share for instance: hold, keep its documents.
            changes.append(Change("*folder*", "every document in the folder", "held",
                                  reason="every document in the folder would be removed; the folder may be missing"))
            removed = [d for d in removed if d not in folder_rows]
        if rows and len(removed) == len(rows) and not accepted:
            changes.append(Change("*", "every document", "held",
                                  reason="every document would be removed; the sources may be missing"))
            removed = []

        if accepted or removed:
            new_rows = {d: r for d, r in rows.items() if d not in removed}
            new_docs = {d: r for d, r in docs.items() if d not in removed}
            for did, a in accepted.items():
                new_rows[did], new_docs[did] = a["row"], a["record"]
            order = sorted(new_docs)
            passages = list(chunk.iter_passages(new_docs[d] for d in order))
            old_pairs = {(p["passage_id"], p["text"]) for p in old_passages}
            new_pairs = {(p["passage_id"], p["text"]) for p in passages}
            for did in sorted(accepted) + removed:
                a = accepted.get(did)
                gone = sum(1 for pid, t in old_pairs - new_pairs if pid.startswith(f"{did}:"))
                came = sum(1 for pid, t in new_pairs - old_pairs if pid.startswith(f"{did}:"))
                if a is None:
                    changes.append(Change(did, rows[did]["title"], "removed", rows[did]["sha256"], "", gone, came))
                else:
                    changes.append(Change(did, a["row"]["title"], "changed" if a["old_sha"] else "added",
                                          a["old_sha"], a["row"]["sha256"], gone, came,
                                          reason=f"accepted by {accept[2]} at {at}" if accept and did == accept[0]
                                          else ""))
            self._apply(accepted, removed, [new_rows[d] for d in order], [new_docs[d] for d in order],
                        passages, old_passages, [rows[d]["file"] for d in removed])
            # The running app swaps the new version in before anything reports
            # the change: the log, the last change and each document's time say
            # what the app serves, never what is only on disk.
            swapped, failure = True, ""
            if self.on_applied is not None:
                try:
                    swapped = bool(self.on_applied())
                except Exception as e:
                    swapped = False
                    failure = f"{type(e).__name__}: {str(e)[:200]}"
                if not swapped:
                    failure = swap_failure(failure)
            if swapped:
                for c in changes:
                    if c.change in ("added", "changed", "removed"):
                        if c.change == "removed":  # nothing to show for it any more
                            state.setdefault("documents", {}).pop(c.doc_id, None)
                            state.setdefault("document_changes", {}).pop(c.doc_id, None)
                            continue
                        state.setdefault("documents", {})[c.doc_id] = at
                        # "added" until the document changes for the first time.
                        state.setdefault("document_changes", {})[c.doc_id] = c.change
                state["last_change"] = at
                state["last_failure"] = ""
            else:
                state["last_failure"] = failure
        if accept is not None:  # only that document's hold is settled
            held_now = {d: h for d, h in held_before.items() if d != accept[0]}
        state["held"] = held_now
        state["last_check"] = at
        state["last_trigger"] = trigger
        applied = bool(accepted or removed)
        problems = [c.as_dict() for c in changes if c.change in ("held", "unreachable")]
        entry = {"at": at, "trigger": trigger, "status": "applied" if applied else ("held" if problems else "no_change"),
                 "documents": [c.as_dict() for c in changes]}
        if applied and state.get("last_failure"):
            entry.update(status="failed", reason=state["last_failure"])
        # A check that changed nothing is logged only when what it could not read differs from last time.
        signature = sha256(json.dumps(sorted((p["doc_id"], p["change"], p.get("reason", "")) for p in problems))
                           .encode("utf-8"))
        if applied or (problems and signature != state.get("last_problems")):
            state["last_problems"] = signature if problems else ""
            self._record(entry, state)
        else:
            if not problems:
                state["last_problems"] = ""
            _write_atomic(self.state_path, json.dumps(state, ensure_ascii=False, indent=1))
        return CheckResult(entry, applied, changes)

    def _apply(self, accepted: dict[str, dict[str, Any]], removed: list[str], rows: list[dict[str, str]],
               docs: list[dict[str, Any]], passages: list[dict[str, Any]], old_passages: list[dict[str, Any]],
               removed_files: list[str] = ()) -> None:
        self.files.mkdir(parents=True, exist_ok=True)
        for did, a in accepted.items():
            (self.files / a["row"]["file"]).write_bytes(a["data"] or b"")
            ver = self.versions / did / f"{a['row']['sha256']}.json"
            if not ver.is_file():
                _write_atomic(ver, json.dumps(a["record"], ensure_ascii=False))
        # Versions of documents in use before versions were kept, so old answers keep their text.
        for d in docs:
            ver = self.versions / d["doc_id"] / f"{d['sha256']}.json"
            if not ver.is_file():
                _write_atomic(ver, json.dumps(d, ensure_ascii=False))
        # Passages before documents before the manifest: a reader that sees the
        # new manifest also finds the files it describes.
        _write_atomic(Path(self.profile.passages), _jsonl(passages))
        _write_atomic(Path(self.profile.documents), _jsonl(docs))
        _write_atomic(Path(self.profile.manifest), _manifest_text(rows))
        for name in removed_files:  # by the file name the manifest gave it
            if name and Path(name).name == name:
                (self.files / name).unlink(missing_ok=True)
        try:
            self._update_vectors(passages, old_passages)
        except Exception as e:  # the next start rebuilds a store that did not follow
            print(f"warning: vector store not updated for {self.profile.id} ({type(e).__name__}: {e})",
                  file=sys.stderr)

    def _update_vectors(self, passages: list[dict[str, Any]], old_passages: list[dict[str, Any]]) -> None:
        """Upsert and delete by passage id, and set the store's signature to the new passages'."""
        from dalil import vectors as vstore
        from dalil.retrieve import make_retriever

        retriever = (self.retriever_factory or make_retriever)(Path(self.profile.passages))
        if getattr(retriever, "embedder", None) is None or getattr(retriever, "store", "") != "chroma":
            return
        from dalil.retrieve import HybridRetriever, Retriever as _R

        # The signature the collection must hold for a delta to be right: the
        # previous passages'. Otherwise it is left stale and the next open rebuilds it.
        expected = None
        if old_passages:
            before = HybridRetriever(_R(old_passages), retriever.embedder, store="chroma",
                                     store_dir=retriever.store_dir)
            expected = before._signature(before._passage_vectors())
        vectors = retriever._passage_vectors()  # embeds only texts the cache lacks
        from dalil.retrieve import Retriever

        # Compared on the text that is embedded, heading included.
        old = {p["passage_id"]: Retriever.index_text(p) for p in old_passages}
        index = {p["passage_id"]: i for i, p in enumerate(passages)}
        upserts = {pid: vectors[i] for pid, i in index.items() if old.get(pid) != Retriever.index_text(passages[i])}
        deletes = [pid for pid in old if pid not in index]
        if self.before_vectors is not None:
            self.before_vectors()
        vstore.apply_delta(retriever.store_dir, upserts, deletes, retriever._signature(vectors), len(passages),
                           expected=expected)

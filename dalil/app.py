"""The local HTTP app: ask, inspect, review.

Serves the JSON API under /api and, when the folder exists, the reviewer UI
in web/ at /. It binds to 127.0.0.1 by default (scripts/serve.py refuses any
non-loopback host): page text and the original documents are private.

    uv run python scripts/serve.py
"""

from __future__ import annotations

import csv
import functools
import json
import mimetypes
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping

from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dalil import datasource
from dalil.corpus import doc_id as manifest_doc_id
from dalil.corpus import load_manifest, resolve_corpus_dir
from dalil.draft import ExtractiveDrafter, FallbackDrafter, LLMDrafter
from dalil.hmem import HMem
from dalil.pipeline import Pipeline, cited_passages
from dalil.safety import redact
from dalil.store import ReviewError

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCUMENTS = REPO_ROOT / "build" / "documents.jsonl"
DEFAULT_WEB = REPO_ROOT / "web"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
ALLOWED_HOSTS = ("127.0.0.1", "localhost")
MAX_QUESTION_CHARS = 2000


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class StopReuseIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=200)
    note: str = Field(default="", max_length=4000)


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=200)
    note: str = Field(default="", max_length=4000)


_SITE_SUFFIX = re.compile(r"\s*\|\s*The Official (?:Platform|Portal) of the UAE Government\s*$", re.IGNORECASE)


def display_title(title: str | None) -> str | None:
    """A page title without the portal's site-name suffix, for the screen."""
    return _SITE_SUFFIX.sub("", title) if title else title


def load_documents(path: Path | str = DEFAULT_DOCUMENTS) -> dict[str, dict[str, Any]]:
    """doc_id -> {title, publisher, source_url, pages: {page: text}} from build/documents.jsonl."""
    out: dict[str, dict[str, Any]] = {}
    path = Path(path)
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            out[d["doc_id"]] = {
                "title": display_title(d.get("title")), "publisher": d.get("publisher"),
                "source_url": d.get("source_url"),
                "pages": {int(p["page"]): p.get("text") or "" for p in d.get("pages") or []},
            }
    return out


def default_zetaris_probe() -> bool:
    """True when Zetaris itself answers. The health endpoint no longer uses it by
    default: it reports the source the pipeline actually uses."""
    try:
        from dalil import zetaris as z

        z.Client(timeout=5).sql("SELECT 1")
        return True
    except Exception:
        return False


@functools.cache
def open_table_meta(table: str) -> dict[str, str | None]:
    """Title and Bayanat page for an open-data table, from data/open/tables.csv and SOURCES.csv."""
    base = Path(__file__).resolve().parent.parent / "data" / "open"
    name = table.split(".")[-1].lower()
    try:
        with (base / "tables.csv").open(newline="", encoding="utf-8") as fh:
            files = {r["table"].lower(): r["file"] for r in csv.DictReader(fh)}
        with (base / "SOURCES.csv").open(newline="", encoding="utf-8") as fh:
            sources = {r["file"]: r for r in csv.DictReader(fh)}
    except OSError:
        return {}
    src = sources.get(files.get(name, ""), {})
    # Combined files list each source page, separated by "; ". Link the first.
    url = (src.get("portal_url") or "").split(";")[0].strip()
    return {"title": src.get("title"), "source_url": url or None}


def data_kind(result: Mapping[str, Any]) -> str:
    """Which source ran a stored lookup. Records saved before the local
    database existed carry no source; rows in them came from Zetaris."""
    if "source" in result:
        return result.get("source") or ""
    return datasource.KIND_ZETARIS if result.get("rows") else ""


@dataclass
class KnowledgeBase:
    """One loaded knowledge base: its pipeline (passages, store, screener,
    open data), its page text and the original files it may serve."""

    id: str
    name: str
    country: str
    pipeline: Pipeline
    documents: Mapping[str, Mapping[str, Any]]
    manifest: dict[str, str]
    corpus: Path | None
    labels: Mapping[str, str] = field(default_factory=dict)  # ask_label, example_question
    profile: Any = None  # dalil.kb.Profile, when loaded from one
    files_hash: str = ""  # the manifest and passages this was loaded from

    @property
    def updater(self) -> Any:
        """The updater for a knowledge base kept current from its sources, else None."""
        if self.profile is None or getattr(self.profile, "sources", None) is None:
            return None
        from dalil.updates import Updater
        return Updater(self.profile)

    def summary(self) -> dict[str, Any]:
        out = {"id": self.id, "name": self.name, "country": self.country,
               "documents": len(self.documents) or len(self.manifest), "passages": len(self.pipeline.passages),
               **self.labels}
        updater = self.updater
        if updater is not None:
            state = updater.state()
            out["updates"] = {"last_check": state.get("last_check"), "last_change": state.get("last_change"),
                              "sources": self.profile.sources.summary()}
        return out

    def page(self, did: str, page: int, version: str | None = None) -> tuple[Mapping[str, Any], str] | None:
        """(document, its page text) now, or as it was at `version` when that version was kept."""
        updater = self.updater
        if version and updater is None:
            return None  # this knowledge base keeps no versions
        if version and updater is not None:
            doc = updater.version(did, version)
            if doc is None:
                return None
            pages = {int(p["page"]): p.get("text") or "" for p in doc.get("pages") or []}
            if page not in pages:
                return None
            return {"title": display_title(doc.get("title")), "publisher": doc.get("publisher"),
                    "source_url": doc.get("source_url")}, pages[page]
        doc = self.documents.get(did)
        if doc is None or page not in doc["pages"]:
            return None
        return doc, doc["pages"][page]


class Library:
    """The knowledge bases the app can serve, and which one is active.

    Profiles load on first use and stay in memory, so switching back is
    instant. A switch changes what new questions are answered from; a question
    already asked stays with the knowledge base that answered it.
    """

    def __init__(self, active: KnowledgeBase, choices: Mapping[str, Mapping[str, Any]] | None = None,
                 build: Callable[[str], KnowledgeBase] | None = None):
        self.loaded: dict[str, KnowledgeBase] = {active.id: active}
        self.active = active
        # id -> {"name", "country", "documents", "passages"} for the selector, before loading.
        self.choices = dict(choices or {active.id: active.summary()})
        self.build = build
        self._lock = threading.Lock()
        self._refresh_locks: dict[str, threading.Lock] = {}
        self._locks_lock = threading.Lock()

    def switch(self, kb_id: str) -> KnowledgeBase:
        with self._lock:
            if kb_id not in self.loaded:
                if kb_id not in self.choices or self.build is None:
                    raise KeyError(kb_id)
                self.loaded[kb_id] = self.build(kb_id)
            self.active = self.loaded[kb_id]
            return self.active

    def preload(self, ids: Iterable[str] | None = None) -> None:
        """Load knowledge bases ahead of a switch, so the switch itself is instant.
        Run in a background thread; a failure leaves that one to load on switch."""
        for kb_id in list(ids if ids is not None else self.choices):
            with self._lock:
                if kb_id in self.loaded or self.build is None:
                    continue
                try:
                    self.loaded[kb_id] = self.build(kb_id)
                except Exception as e:
                    print(f"warning: knowledge base {kb_id} not preloaded ({type(e).__name__}: {e})",
                          file=sys.stderr)

    SWAP_WAIT = 5.0
    REFRESH_WAIT = 30.0

    def replace(self, kb: KnowledgeBase) -> bool:
        """Put a newly built version of a loaded knowledge base in place. A
        question already running keeps the version it started with. Waits at
        most SWAP_WAIT seconds for the lock; False when it could not."""
        if not self._lock.acquire(timeout=self.SWAP_WAIT):
            return False
        try:
            was_active = self.active.id == kb.id
            self.loaded[kb.id] = kb
            if was_active:
                self.active = kb
            if kb.id in self.choices:
                self.choices[kb.id] = {**self.choices[kb.id], **kb.summary()}
            return True
        finally:
            self._lock.release()

    def refresh(self, kb_id: str, trigger: str) -> dict[str, Any]:
        """Check one knowledge base's sources, apply what changed and swap the
        new version in. Never raises: a failure leaves the old version in use
        and is returned (and logged by the updater when it got that far)."""
        kb = self.loaded.get(kb_id)
        updater = kb.updater if kb is not None else None
        if updater is None:
            return {"status": "no_sources", "knowledge_base": kb_id}
        with self._locks_lock:  # its own lock: a refresh never waits behind a switch
            lock = self._refresh_locks.setdefault(kb_id, threading.Lock())
        # One refresh per knowledge base at a time, across check, build and swap,
        # so an older build is never swapped in over a newer one.
        if not lock.acquire(timeout=self.REFRESH_WAIT):
            return {"status": "busy", "reason": "another check of this knowledge base is running",
                    "knowledge_base": kb_id}
        try:
            return self._refresh(kb_id, trigger)
        finally:
            lock.release()

    def _refresh(self, kb_id: str, trigger: str) -> dict[str, Any]:
        kb = self.loaded[kb_id]
        updater = self._prepare(kb)
        try:
            try:
                result = updater.check(trigger)
            except TimeoutError as e:  # the updater's lock only
                return {"status": "busy", "reason": str(e), "knowledge_base": kb_id}
            entry = result.entry
            current = self.loaded[kb_id]
            if not result.applied and _files_hash(current.profile) != current.files_hash and self.build is not None:
                # The files on disk are newer than the version in use (a standalone
                # update, or an earlier swap that failed): swap them in now.
                from dalil.updates import swap_failure
                try:
                    swapped = self.replace(self.build(kb_id))
                    reason = "" if swapped else swap_failure()
                except Exception as e:
                    swapped, reason = False, swap_failure(f"{type(e).__name__}: {str(e)[:200]}")
                if not swapped:
                    entry = {"at": _now(), "trigger": trigger, "status": "failed", "reason": reason, "documents": []}
                    state = updater.state()
                    if state.get("last_failure") != reason:  # the same failure again: logged once
                        updater._record(entry, {**state, "last_failure": reason})
                    else:
                        updater._record_state({**state, "last_check": entry["at"]})
                    return entry
                if swapped:
                    entry = {"at": _now(), "trigger": trigger, "status": "applied",
                             "reason": "the version on disk is now the one in use", "documents": []}
                    updater._record(entry, {**updater.state(), "last_change": entry["at"], "last_failure": ""})
            if entry.get("status") != "failed":
                state = updater.state()
                if state.get("last_failure"):
                    updater._record_state({**state, "last_failure": ""})
            return entry
        except Exception as e:
            print(f"warning: update of {kb_id} failed ({type(e).__name__}: {e})", file=sys.stderr)
            reason = f"{type(e).__name__}: {str(e)[:300]}"
            entry = {"at": _now(), "trigger": trigger, "status": "failed", "reason": reason, "documents": []}
            try:
                state = {**updater.state(), "last_check": entry["at"]}
                if state.get("last_failure") == reason:  # the same failure again: logged once
                    updater._record_state(state)
                else:
                    updater._record(entry, {**state, "last_failure": reason})
            except Exception:
                pass
            return entry

    def _prepare(self, kb: KnowledgeBase) -> Any:
        """The knowledge base's updater, wired to this library: the version in
        use moves to memory before the store changes, and the new version is
        built and swapped in before the update is reported."""
        updater = kb.updater
        retire = getattr(kb.pipeline.retriever, "retire", None)
        updater.before_vectors = retire if callable(retire) else None
        if self.build is not None:
            updater.on_applied = lambda: self.replace(self.build(kb.id))
        return updater

    def accept(self, kb_id: str, doc_id: str, sha: str, reviewer: str) -> dict[str, Any]:
        """Apply one held version on a person's word, then swap it in. Raises
        ValueError when that version is not held now."""
        kb = self.loaded.get(kb_id)
        updater = kb.updater if kb is not None else None
        if updater is None:
            raise ValueError("this knowledge base names no sources")
        with self._locks_lock:
            lock = self._refresh_locks.setdefault(kb_id, threading.Lock())
        if not lock.acquire(timeout=self.REFRESH_WAIT):
            raise ValueError("another check of this knowledge base is running; try again")
        try:
            return self._prepare(kb).accept(doc_id, sha, reviewer).entry
        except TimeoutError as e:
            raise ValueError(str(e)) from None
        finally:
            lock.release()

    def list(self) -> list[dict[str, Any]]:
        out = []
        for kb_id, info in sorted(self.choices.items()):
            kb = self.loaded.get(kb_id)
            out.append({**info, **(kb.summary() if kb else {}), "id": kb_id,
                        "active": kb_id == self.active.id, "loaded": kb is not None})
        return out

    def for_question(self, qid: str) -> KnowledgeBase:
        """The loaded knowledge base whose store holds this question, active first."""
        for kb in (self.active, *[k for k in self.loaded.values() if k is not self.active]):
            if kb.pipeline.store.get(qid) is not None:
                return kb
        return self.active

    def for_document(self, did: str) -> KnowledgeBase:
        for kb in (self.active, *[k for k in self.loaded.values() if k is not self.active]):
            if did in kb.documents or did in kb.manifest:
                return kb
        return self.active


def _now() -> str:
    from dalil.updates import now_utc
    return now_utc()


def _files_hash(profile: Any) -> str:
    """A hash of the manifest and passages files a profile points at."""
    from dalil import reuse
    if profile is None:
        return ""
    return reuse.documents_hash(profile.manifest, profile.passages)


class AcceptIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=120)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: str = Field(min_length=1, max_length=200)


class KnowledgeBaseIn(BaseModel):
    id: str = Field(min_length=1, max_length=32)


def create_app(
    pipeline: Pipeline | None,
    documents: Mapping[str, Mapping[str, Any]] | None = None,
    manifest: Mapping[str, str] | None = None,
    corpus_dir: Path | str | None = None,
    web_dir: Path | str | None = DEFAULT_WEB,
    zetaris_probe: Callable[[], bool] | None = None,
    library: Library | None = None,
) -> FastAPI:
    """Serve one knowledge base (pipeline, documents, manifest, corpus_dir), or
    several through `library`. manifest maps doc_id -> file name inside
    corpus_dir; only those files are served."""
    if library is None:
        if pipeline is None:
            raise ValueError("create_app needs a pipeline or a library")
        corpus = Path(corpus_dir).expanduser().resolve() if corpus_dir else None
        library = Library(KnowledgeBase("default", "Knowledge base", "", pipeline, dict(documents or {}),
                                        dict(manifest or {}), corpus))
    lib = library
    app = FastAPI(title="Dalil", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.library = lib
    # Binding to loopback is not enough on its own: a page that rebinds its own
    # hostname to 127.0.0.1 could read the private page text. Only accept
    # requests addressed to this machine by name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next: Callable[..., Any]) -> Any:
        """A browser sends Origin on cross-site requests. Only this app's own page
        may call the API, so another site cannot approve answers or read text."""
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != request.headers.get("host", ""):
            return JSONResponse({"detail": "cross-site requests are not accepted"}, status_code=403)
        return await call_next(request)

    def detail(qid: str) -> dict[str, Any]:
        kb = lib.for_question(qid)
        rec = kb.pipeline.store.get(qid)
        if rec is None:
            raise HTTPException(404, "no such question")

        def doc_meta(did: str | None) -> Mapping[str, Any]:
            return kb.documents.get(did or "", {})

        retrieval = [
            {"passage_id": h["passage_id"], "doc_id": h["doc_id"], "title": doc_meta(h["doc_id"]).get("title"),
             "page": h["page"], "score": h["score"], "heading": h["heading"], "text": h["text"],
             "start": h["start"], "end": h["end"]}
            for h in rec["retrieval"]
        ]
        data = [{"table": d["table"], "sql": d["sql"], "rows": d["rows"], "note": d["note"],
                 "source": data_kind(d), "source_label": datasource.source_label(data_kind(d))}
                for d in rec["data"]]
        check = rec["check"]
        versions = drafted_versions(rec, kb.pipeline.store)
        changed: dict[str, str] = {}
        if check:
            check = json.loads(json.dumps(check))
            for s in check.get("sentences", []):
                for c in s.get("citations", []):
                    if c.get("doc_id"):
                        meta = doc_meta(c["doc_id"])
                        c["title"], c["source_url"] = meta.get("title"), meta.get("source_url")
                        if c["doc_id"] in versions:
                            # The document as it was when this answer was drafted.
                            c["version"] = versions[c["doc_id"]]
                            c["changed_since"] = kb.pipeline.doc_versions.get(c["doc_id"]) != c["version"]
                            if c["changed_since"]:
                                old = kb.page(c["doc_id"], int(c.get("page") or 1), c["version"])
                                c["title"] = c["title"] or (old[0].get("title") if old else None)
                                changed[c["doc_id"]] = c["title"] or c["doc_id"]
                    else:
                        meta = open_table_meta(c.get("table") or "")
                        c["title"], c["source_url"] = meta.get("title") or c.get("table"), meta.get("source_url")
                        ran = next((d for d in data if d["table"] == c.get("table") and d["sql"] == c.get("sql")),
                                   None) or next((d for d in data if d["table"] == c.get("table")), None)
                        c["source_label"] = ran["source_label"] if ran else None
        return {
            "id": rec["id"], "question": rec["question"], "flags": rec["flags"], "status": rec["status"],
            "created_at": rec["created_at"], "retrieval": retrieval, "data": data, "check": check,
            "review": rec["review"], "audit": rec["audit"], "knowledge_base": kb.id,
            "reused_from": rec.get("reused_from"), "reuse_stopped": rec.get("reuse_stopped"),
            "reusable": rec.get("reusable", False),
            **({"sources_changed": [{"doc_id": d, "title": t} for d, t in sorted(changed.items())]}
               if changed else {}),
        }

    def changed_on_disk(kb: KnowledgeBase, qid: str) -> list[dict[str, str]]:
        """Cited documents whose files changed after the answer was drafted, even
        before the new version is swapped in, so approval is refused at once."""
        if kb.updater is None:
            return []
        try:
            from dalil.corpus import doc_id as _doc_id, load_manifest
            disk = {_doc_id(r["file"]): (r["sha256"], r["title"]) for r in load_manifest(kb.profile.manifest)}
        except Exception:
            return []
        rec = kb.pipeline.store.get(qid) or {}
        versions = drafted_versions(rec, kb.pipeline.store)
        cited = {c["doc_id"] for s in (rec.get("check") or {}).get("sentences", []) if s.get("kept")
                 for c in s.get("citations", []) if c.get("doc_id")}
        return [{"doc_id": d, "title": disk.get(d, ("", d))[1]} for d in sorted(cited)
                if d in versions and disk.get(d, ("", ""))[0] != versions[d]]

    def drafted_versions(rec: Mapping[str, Any], store: Any = None) -> dict[str, str]:
        """The document versions an answer was drafted from. A reused answer went
        out with the text of the approval it copies, so it carries that one's."""
        for a in rec.get("audit") or []:
            if a.get("kind") == "document_versions":
                return dict((a.get("detail") or {}).get("versions") or {})
        source = rec.get("reused_from")
        if source and store is not None and source != rec.get("id"):
            original = store.get(source)
            if original is not None and not original.get("reused_from"):
                return drafted_versions(original, None)
        return {}

    @app.post("/api/questions")
    def post_question(body: QuestionIn) -> dict[str, Any]:
        if not body.question.strip():
            raise HTTPException(422, "question is empty")
        rec = lib.active.pipeline.answer(body.question)
        return {"id": rec.id, "status": rec.status}

    @app.get("/api/questions")
    def list_questions() -> list[dict[str, Any]]:
        return lib.active.pipeline.store.list()

    @app.get("/api/questions/{qid}")
    def get_question(qid: str) -> dict[str, Any]:
        return detail(qid)

    @app.post("/api/questions/{qid}/review")
    def review(qid: str, body: ReviewIn) -> dict[str, Any]:
        kb = lib.for_question(qid)
        # Reviewers type free text too. Redact it before it reaches the store or
        # H-MEM's append-only ledger, which can never be scrubbed afterwards.
        # Both the UAE formats and this knowledge base's own are removed.
        reviewer, _ = kb.pipeline.screener.redact(redact(body.reviewer)[0])
        note, _ = kb.pipeline.screener.redact(redact(body.note)[0])
        if body.decision == "approve":
            stale = detail(qid).get("sources_changed") or changed_on_disk(kb, qid)
            if stale:
                names = ", ".join(s["title"] for s in stale)
                raise HTTPException(409, f"{names} changed after this answer was drafted, so it cannot be approved. "
                                         "Ask the question again to get an answer from the current text.")
        try:
            kb.pipeline.store.review(qid, body.decision, reviewer, note)
        except KeyError:
            raise HTTPException(404, "no such question") from None
        except ReviewError as e:
            raise HTTPException(409, str(e)) from None
        remember_review(kb, qid, body.decision, reviewer, note)
        return detail(qid)

    @app.post("/api/questions/{qid}/stop-reuse")
    def stop_reuse(qid: str, body: StopReuseIn) -> dict[str, Any]:
        """Stop reusing an approved answer, from the answer itself or from one
        reused from it. The same question then waits for a reviewer again."""
        kb = lib.for_question(qid)
        reviewer, _ = kb.pipeline.screener.redact(redact(body.reviewer)[0])
        note, _ = kb.pipeline.screener.redact(redact(body.note)[0])
        try:
            kb.pipeline.store.stop_reuse(qid, reviewer, note)
        except KeyError:
            raise HTTPException(404, "no such question") from None
        except ReviewError as e:
            raise HTTPException(409, str(e)) from None
        return detail(qid)

    def remember_review(kb: KnowledgeBase, qid: str, decision: str, reviewer: str, note: str) -> None:
        """Write the decision to the review memory, and log the outcome either way."""
        memory = kb.pipeline.memory
        store = kb.pipeline.store
        if memory is None:
            return
        try:
            out = write_memory(kb, memory, qid, decision, reviewer, note)
        except Exception as e:  # the review is saved; never turn it into an error here
            store.event(qid, "memory_written", {"available": False, "error": type(e).__name__})
            return
        if out is None:
            store.event(qid, "memory_written", {"available": False})
        else:
            store.event(qid, "memory_written", {"available": True, "memory_id": out["memory"]["id"],
                                                "kind": out["memory"].get("kind"), "passages": out["passages"]})

    def write_memory(kb: KnowledgeBase, memory: Any, qid: str, decision: str, reviewer: str,
                     note: str) -> dict[str, Any] | None:
        rec = kb.pipeline.store.get(qid) or {}
        check = rec.get("check") or {}
        cited = cited_passages(check)
        out = memory.remember(decision, qid, rec.get("question", ""), reviewer, cited,
                              answer=check.get("answer", ""), note=note)
        if not out or not isinstance(out.get("memory"), dict) or not out["memory"].get("id"):
            return None
        return {**out, "passages": len(cited)}

    @app.get("/api/documents/{did}/pages/{page}")
    def get_page(did: str, page: int, version: str | None = None) -> dict[str, Any]:
        """A page now, or, with ?version=<sha256>, as it was in that version of
        the document, which an answer drafted earlier cites."""
        found = None
        if version:
            for kb in (lib.active, *[k for k in lib.loaded.values() if k is not lib.active]):
                found = kb.page(did, page, version)
                if found is not None:
                    break
        else:
            found = lib.for_document(did).page(did, page)
        if found is None:
            raise HTTPException(404, "no such page")
        doc, text = found
        return {"doc_id": did, "title": doc.get("title"), "publisher": doc.get("publisher"),
                "source_url": doc.get("source_url"), "page": page, "text": text,
                **({"version": version} if version else {})}

    @app.get("/api/documents/{did}/file")
    def get_file(did: str) -> FileResponse:
        kb = lib.for_document(did)
        name = kb.manifest.get(did)
        if not name or kb.corpus is None:
            raise HTTPException(404, "no such document")
        path = (kb.corpus / name).resolve()
        if path.parent != kb.corpus or not path.is_file():
            raise HTTPException(404, "document file not found")
        media = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if media == "text/html":
            media = "text/html; charset=utf-8"
        # The originals are scraped pages with their own scripts. Sandbox them so
        # nothing in them can call this API from this origin.
        return FileResponse(path, media_type=media, headers={
            "Content-Security-Policy": "sandbox",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        kb = lib.active
        pipeline = kb.pipeline
        memory = pipeline.memory.health() if pipeline.memory is not None else None
        source = pipeline.data_source_status()
        # zetaris stays for older screens: true only when Zetaris itself serves the data.
        zetaris = bool(zetaris_probe()) if zetaris_probe is not None else (
            source["connected"] and source["kind"] == datasource.KIND_ZETARIS)
        out = {"ok": True, "zetaris": zetaris, "data_source": source, "passages": len(pipeline.passages),
               "knowledge_base": kb.summary(), "review_mode": pipeline.review_mode,
               "memory": bool(memory), "memories": (memory or {}).get("memories", 0)}
        search_status = getattr(pipeline.retriever, "search_status", None)
        if callable(search_status):
            out["search"] = search_status()
        return out

    @app.get("/api/knowledge-bases")
    def knowledge_bases() -> list[dict[str, Any]]:
        return lib.list()

    @app.post("/api/knowledge-base")
    def switch_knowledge_base(body: KnowledgeBaseIn) -> dict[str, Any]:
        started = time.monotonic()
        try:
            kb = lib.switch(body.id)
        except KeyError:
            raise HTTPException(404, "no such knowledge base") from None
        return {"knowledge_base": kb.summary(), "seconds": round(time.monotonic() - started, 2)}

    @app.get("/api/knowledge-base/updates")
    def knowledge_base_updates() -> dict[str, Any]:
        """The active knowledge base's sources, its documents and its recent updates."""
        kb = lib.active
        updater = kb.updater
        if updater is None:
            return {"knowledge_base": kb.id, "sources": None, "documents": [], "updates": []}
        state = updater.state()
        return {"knowledge_base": kb.id, "sources": kb.profile.sources.summary(),
                "last_check": state.get("last_check"), "last_change": state.get("last_change"),
                "documents": serving_documents(kb, state), "held": updater.held(), "updates": updater.log(20)}

    def serving_documents(kb: KnowledgeBase, state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Each document as the version in use has it, not as the files on disk do."""
        changed = state.get("documents") or {}
        kinds = dict(state.get("document_changes") or {})
        if any(d not in kinds for d in kb.pipeline.doc_versions):
            # State written before kinds were kept: read them from the update log, newest first.
            for e in reversed(kb.updater.log(200) if kb.updater else []):
                for c in e.get("documents") or []:
                    if c.get("change") in ("added", "changed"):
                        kinds[c["doc_id"]] = c["change"]
        return [{"doc_id": d, "title": (kb.documents.get(d) or {}).get("title") or d, "sha256": sha,
                 "source_url": (kb.documents.get(d) or {}).get("source_url"), "last_changed": changed.get(d),
                 "change": kinds.get(d, "added")}
                for d, sha in sorted(kb.pipeline.doc_versions.items())]

    @app.post("/api/knowledge-base/updates/accept")
    def accept_update(body: AcceptIn) -> dict[str, Any]:
        """Apply exactly the held version of one document a reviewer has read."""
        kb = lib.active
        reviewer, _ = kb.pipeline.screener.redact(redact(body.reviewer)[0])
        try:
            entry = lib.accept(kb.id, body.doc_id, body.sha256, reviewer)
        except ValueError as e:
            raise HTTPException(409, str(e)) from None
        return {"update": entry, "knowledge_base": lib.loaded[kb.id].summary()}

    @app.post("/api/knowledge-base/refresh")
    def refresh_knowledge_base() -> dict[str, Any]:
        """Check the active knowledge base's sources now, as the watcher does."""
        kb_id = lib.active.id
        entry = lib.refresh(kb_id, "refresh button")
        if entry.get("status") == "no_sources":
            raise HTTPException(409, "this knowledge base names no sources to check")
        return {"update": entry, "knowledge_base": lib.loaded[kb_id].summary()}

    if web_dir is not None and Path(web_dir).is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
    return app


def manifest_map(path: Path | str | None = None) -> dict[str, str]:
    rows = load_manifest(path) if path else load_manifest()
    return {manifest_doc_id(r["file"]): r["file"] for r in rows}


def build_knowledge_base(profile: Any) -> KnowledgeBase:
    """Load one profile (dalil.kb.Profile) the way the reviewer screen uses it.
    A knowledge base with sources and nothing built yet is built from them first."""
    if getattr(profile, "sources", None) is not None and not Path(profile.passages).is_file():
        from dalil.updates import Updater
        try:
            Updater(profile).check("first build")
        except Exception as e:
            print(f"warning: knowledge base {profile.id} not built ({type(e).__name__}: {e})", file=sys.stderr)
    # Hashed before anything is read: if an update lands while this loads, the
    # hash is the older one, so the next check sees the mismatch and rebuilds.
    files_hash = _files_hash(profile)
    # The model drafts when it answers; otherwise the extractive drafter does,
    # and the audit trail records which one ran and why.
    drafter = FallbackDrafter(LLMDrafter(audience=profile.audience, manifest=profile.manifest,
                                                documents=profile.documents), ExtractiveDrafter())
    memory = HMem() if profile.review_memory else None
    pipeline = Pipeline.from_profile(profile, memory=memory, drafter=drafter)
    corpus = profile.corpus_dir or resolve_corpus_dir()
    try:
        files = manifest_map(profile.manifest)
    except Exception:  # no manifest: pages still show, originals are not served
        files = {}
    kb = KnowledgeBase(profile.id, profile.name, profile.country, pipeline, load_documents(profile.documents),
                       files, Path(corpus).expanduser().resolve(), profile.labels, profile=profile,
                       files_hash=files_hash)
    try:  # embed the passages now, so the first question after a switch is not the slow one
        pipeline.retriever.search("warm up", 1)
    except Exception:
        pass
    return kb


def create_default_app() -> FastAPI:
    """The app over the knowledge base DALIL_KB names (default "uae": build/,
    data/open/ and the private corpus in $DALIL_CORPUS_DIR or ./corpus), with
    every other profile under kb/ ready to switch to from the screen."""
    from dalil import kb as kbmod

    profiles = {}
    for kb_id in kbmod.available():
        try:
            profiles[kb_id] = kbmod.load(kb_id)
        except kbmod.ProfileError as e:
            print(f"warning: knowledge base {kb_id} skipped: {e}", file=sys.stderr)
    active = kbmod.active_id()
    if active not in profiles:
        raise kbmod.ProfileError(f"DALIL_KB={active!r} is not a usable knowledge base; have: "
                                 f"{', '.join(sorted(profiles)) or 'none'}")
    choices = {i: p.summary(kbmod.count_documents(p.documents), kbmod.count_documents(p.passages))
               for i, p in profiles.items()}
    library = Library(build_knowledge_base(profiles[active]), choices,
                      build=lambda kb_id: build_knowledge_base(profiles[kb_id]))
    # The others load in the background, so switching on the screen is instant.
    threading.Thread(target=library.preload, name="preload-knowledge-bases", daemon=True).start()
    from dalil.updates import watch_seconds
    every = watch_seconds()
    if every:
        threading.Thread(target=watch, args=(library, profiles, every), name="watch-sources", daemon=True).start()
    return create_app(None, library=library)


def watch(library: Library, profiles: Mapping[str, Any], every: int, rounds: int | None = None,
          tick: float = 1.0) -> None:
    """Check each loaded knowledge base that names sources, every `every`
    seconds or at its profile's own interval. Runs in a background
    thread; a failure is recorded and the old version stays in use."""
    last: dict[str, float] = {}
    n = 0
    while rounds is None or n < rounds:
        n += 1
        for kb_id, profile in profiles.items():
            if getattr(profile, "sources", None) is None or kb_id not in library.loaded:
                continue
            interval = profile.sources.check_every_seconds or every
            if time.monotonic() - last.get(kb_id, -1e18) < interval:
                continue
            last[kb_id] = time.monotonic()
            library.refresh(kb_id, "background check")
        if rounds is None or n < rounds:
            time.sleep(tick)

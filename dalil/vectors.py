"""Where the passage vectors live, and how the closest ones to a question are found.

Two stores answer the same two calls, ``top(query_vector, n)`` and
``scores(query_vector, indices)``, with passages named by their index in the
keyword retriever:

* ``MemoryVectors``: every vector in a Python list, compared one by one. It is
  exact, needs nothing installed, and is the test oracle for the other.
* ``ChromaVectors``: a persistent ChromaDB collection per knowledge base under
  build/vectors/, cosine distance over an HNSW index. ChromaDB is used
  directly, not through ITU's KnowledgeBase class in itu/reference/: that class
  cannot set the index's search parameters, which the exactness gate below
  needs, and it registers ChromaDB's default embedding function on its
  collections. Here telemetry is off, no embedding function is registered,
  and every vector comes from Dalil's own embedder.

DALIL_VECTOR_STORE picks one: ``auto`` (the default) uses ChromaDB when the
package is installed and memory when it is not, ``chroma`` refuses to start
without the package, and ``memory`` is the in-memory search Dalil had before.

The collection is built from Dalil's cached embeddings the first time it is
needed, and rebuilt whenever it does not match the passages: their count and a
hash of every passage id with the text that was embedded, the embedding model,
its prefix, and the vectors' width and values. A file lock lets one process
build a folder's collection at a time. A stale collection is never searched.

ChromaDB's ranking must equal the exact one. The index is asked for more
candidates than wanted (``MARGIN`` more), searched with a wide ``ef_search``,
and the candidates are put in order by their exact dot product with the
question, ties going to the earlier passage as in memory.
tests/test_vector_gate.py holds the gate: the top 50 for every evaluation question
must be the same passages in the same order as the in-memory search.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO_ROOT / "build" / "vectors"
ENV = "DALIL_VECTOR_STORE"
ENV_DIR = "DALIL_VECTOR_DIR"
MODES = ("auto", "chroma", "memory")
COLLECTION = "dalil-passages"
# HNSW settings. ef_search is raised well past the number of candidates asked
# for so the index returns the true nearest ones; tests/test_vector_gate.py checks it.
EF_SEARCH = 400
EF_CONSTRUCTION = 400
MAX_NEIGHBORS = 32
MARGIN = 32
ADD_BATCH = 500


class VectorStoreError(RuntimeError):
    """The vector store is misconfigured or cannot be used."""


class QueryWidthError(ValueError):
    """The question's vector is not as wide as the passage vectors: the
    embedder changed, not the store. The search answers from keywords alone."""


# How long a process waits for another one building the same collection.
LOCK_WAIT = 5.0


def mode(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    value = (environ.get(ENV) or "auto").strip().lower()
    if value not in MODES:
        raise VectorStoreError(f"{ENV}={value!r} is not one of {', '.join(MODES)}")
    return value


def chroma_installed() -> bool:
    """ChromaDB is installed, and this host has the file lock the store's builds take."""
    return importlib.util.find_spec("chromadb") is not None and importlib.util.find_spec("fcntl") is not None


def resolve(environ: Mapping[str, str] | None = None) -> str:
    """The store to use, "chroma" or "memory", from DALIL_VECTOR_STORE.
    Raises VectorStoreError for chroma without the package."""
    chosen = mode(environ)
    if chosen == "chroma" and not chroma_installed():
        raise VectorStoreError(f"{ENV}=chroma but the chromadb package is not installed; "
                               "run: uv sync --extra itu")
    if chosen == "auto":
        return "chroma" if chroma_installed() else "memory"
    return chosen


def store_dir(passages_path: Path | str, environ: Mapping[str, str] | None = None) -> Path:
    """The folder holding one knowledge base's collection, named after its passages file."""
    environ = os.environ if environ is None else environ
    root = Path(environ[ENV_DIR]) if environ.get(ENV_DIR) else DEFAULT_ROOT
    path = Path(passages_path).resolve()
    try:
        rel = path.relative_to(REPO_ROOT).with_suffix("").as_posix()
        name = re.sub(r"[^a-z0-9]+", "-", rel.lower()).strip("-")
    except ValueError:
        name = "path-" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    return root / name


def vector_digest(vectors: Sequence[Sequence[float]]) -> tuple[int, str]:
    """The vectors' width and a hash of their values, as the store keeps them (32-bit)."""
    import numpy as np

    if not len(vectors):
        return 0, hashlib.sha256(b"").hexdigest()
    arr = np.asarray(vectors, dtype=np.float64).astype(np.float32)
    return int(arr.shape[1]), hashlib.sha256(arr.tobytes()).hexdigest()


def signature(ids: Sequence[str], texts: Sequence[str], model: str = "", prefix: str = "",
              width: int = 0, vectors: str = "") -> str:
    """A hash of every passage id with the text embedded for it, the model, its
    prefix, the vectors' width and a digest of the vectors themselves."""
    h = hashlib.sha256(f"model {model}\nprefix {prefix}\ncount {len(ids)}\nwidth {width}\nvectors {vectors}\n"
                       .encode("utf-8"))
    for pid, text in zip(ids, texts, strict=True):
        h.update(pid.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
    return h.hexdigest()


def unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def _top(items: Iterable[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    import heapq
    return heapq.nsmallest(k, items, key=lambda item: (-item[1], item[0]))


class VectorIndex(Protocol):
    name: str

    def __len__(self) -> int: ...

    def top(self, query: Sequence[float], n: int) -> list[tuple[int, float]]: ...

    def scores(self, query: Sequence[float], indices: Iterable[int]) -> dict[int, float]: ...


class MemoryVectors:
    """Exact cosine search over unit vectors held in a Python list."""

    name = "memory"

    def __init__(self, vectors: Sequence[Sequence[float]], normalised: bool = False):
        # Vectors already of unit length are kept as they are: normalising
        # twice can move a score by its last bit and reorder a tie.
        self._vectors = list(vectors) if normalised else [unit(v) for v in vectors]
        self.width = len(self._vectors[0]) if self._vectors else 0

    def _check_width(self, query: Sequence[float]) -> None:
        if self.width and len(query) != self.width:
            raise QueryWidthError(f"the question's vector is {len(query)} wide; the passages' are {self.width}")

    def __len__(self) -> int:
        return len(self._vectors)

    def _dot(self, query: Sequence[float], i: int) -> float:
        return sum(a * b for a, b in zip(query, self._vectors[i]))

    def top(self, query: Sequence[float], n: int) -> list[tuple[int, float]]:
        self._check_width(query)
        return _top(((i, self._dot(query, i)) for i in range(len(self._vectors))), n)

    def scores(self, query: Sequence[float], indices: Iterable[int]) -> dict[int, float]:
        return {i: self._dot(query, i) for i in indices}


def _chromadb() -> Any:
    # Before the import, so nothing in ChromaDB starts with telemetry on.
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError as e:
        raise VectorStoreError("the chromadb package is not installed; run: uv sync --extra itu") from e
    return chromadb, Settings


# One client per folder in this process; ChromaDB does not want two.
_CLIENTS: dict[str, Any] = {}
_CLIENTS_LOCK = threading.Lock()


def _client(directory: Path) -> Any:
    chromadb, Settings = _chromadb()
    key = str(directory.resolve())
    with _CLIENTS_LOCK:
        if key not in _CLIENTS:
            directory.mkdir(parents=True, exist_ok=True)
            _CLIENTS[key] = chromadb.PersistentClient(
                path=key, settings=Settings(anonymized_telemetry=False, allow_reset=False))
        return _CLIENTS[key]


class ChromaVectors:
    """A knowledge base's vectors in a persistent ChromaDB collection.

    ids are the passage ids in the keyword retriever's order; `vectors` is
    called for every passage's vector, in that order, only when the collection
    has to be (re)built.
    """

    name = "chroma"

    def __init__(self, directory: Path | str, ids: Sequence[str], sig: str,
                 vectors: Callable[[], Sequence[Sequence[float]]], *, ef_search: int = EF_SEARCH,
                 margin: int = MARGIN, construction: Mapping[str, int] | None = None):
        self.directory = Path(directory)
        self.ids = list(ids)
        self._index = {pid: i for i, pid in enumerate(self.ids)}
        if len(self._index) != len(self.ids):
            raise VectorStoreError("passage ids are not unique; the vector store needs one id per passage")
        self.signature = sig
        self.ef_search, self.margin = ef_search, margin
        self.construction = {"ef_construction": EF_CONSTRUCTION, "max_neighbors": MAX_NEIGHBORS,
                             **(construction or {})}
        self.rebuilt = False
        self.width = 0
        self._vectors_fn = vectors
        self._client = _client(self.directory)
        self._col = self._open(vectors)

    def __len__(self) -> int:
        return len(self.ids)

    def _fresh(self, col: Any) -> bool:
        meta = col.metadata or {}
        return (meta.get("dalil_signature") == self.signature and meta.get("dalil_count") == len(self.ids)
                and col.count() == len(self.ids))

    def _open(self, vectors: Callable[[], Sequence[Sequence[float]]] | None) -> Any:
        """Open the collection under the folder's lock. With `vectors`, a
        missing or stale collection is (re)built; without, it is a
        VectorStoreError. Waits at most LOCK_WAIT seconds for the lock."""
        # One process at a time checks and builds a folder's collection, so a
        # script never deletes a collection while a server is building it.
        import fcntl
        import time

        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.directory / ".dalil-build.lock", "w") as lock:
            deadline = time.monotonic() + LOCK_WAIT
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise VectorStoreError(f"another process is building {self.directory.name}") from None
                    time.sleep(0.05)
            try:
                return self._open_locked(vectors)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _open_locked(self, vectors: Callable[[], Sequence[Sequence[float]]] | None) -> Any:
        from chromadb.errors import NotFoundError

        broken = False
        try:
            col = self._client.get_collection(COLLECTION, embedding_function=None)
        except NotFoundError:
            col = None
        except Exception as e:  # there, but unreadable: rebuild it
            print(f"vector store: {self.directory.name} cannot be opened ({type(e).__name__}); rebuilding",
                  file=sys.stderr)
            col, broken = None, True
        if col is not None and self._fresh(col):
            with warnings.catch_warnings():  # ChromaDB warns about a collection with no embedding function
                warnings.simplefilter("ignore", DeprecationWarning)
                hnsw = (getattr(col, "configuration", None) or {}).get("hnsw") or {}
            if (hnsw.get("ef_search") or 0) < self.ef_search:
                col.modify(configuration={"hnsw": {"ef_search": self.ef_search}})
            self.width = int((col.metadata or {}).get("dalil_width") or 0)
            return col
        if vectors is None:
            raise VectorStoreError(f"{self.directory.name} now holds another build; not rebuilding it here")
        return self._build(vectors, stale=col is not None or broken)

    def _build(self, vectors: Callable[[], Sequence[Sequence[float]]], stale: bool) -> Any:
        import numpy as np

        vecs = vectors()  # may raise OSError when the embedder is needed and down
        if len(vecs) != len(self.ids):
            raise VectorStoreError("one vector per passage is needed to build the vector store")
        if stale:
            print(f"vector store: {self.directory.name} does not match the passages; rebuilding", file=sys.stderr)
            self._client.delete_collection(COLLECTION)
        col = self._client.create_collection(
            COLLECTION, embedding_function=None,
            configuration={"hnsw": {"space": "cosine", "ef_search": self.ef_search, **self.construction}},
            metadata={"dalil_signature": "building", "dalil_count": -1})
        for start in range(0, len(self.ids), ADD_BATCH):
            end = start + ADD_BATCH
            batch = np.asarray(vecs[start:end], dtype=np.float64)
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            col.add(ids=self.ids[start:end], embeddings=batch / np.where(norms == 0, 1.0, norms))
        self.width = len(vecs[0]) if len(vecs) else 0
        # The signature goes on last, so a build cut short is seen as stale next time.
        col.modify(metadata={"dalil_signature": self.signature, "dalil_count": len(self.ids),
                             "dalil_width": self.width})
        self.rebuilt = True
        return col

    def _dots(self, query: Sequence[float], ids: Sequence[str], embeddings: Any) -> list[tuple[int, float]]:
        import numpy as np

        unknown = [pid for pid in ids if pid not in self._index]
        if unknown:
            raise VectorStoreError(f"the collection returned {len(unknown)} passage id(s) this knowledge base lacks")
        q = np.asarray(query, dtype=np.float64)
        sims = np.asarray(embeddings, dtype=np.float64) @ q if len(ids) else []
        return [(self._index[pid], float(s)) for pid, s in zip(ids, sims)]

    def _check_width(self, query: Sequence[float]) -> None:
        if self.width and len(query) != self.width:
            raise QueryWidthError(f"the question's vector is {len(query)} wide; the passages' are {self.width}")

    def _call(self, fn: Callable[[], Any]) -> Any:
        """Run one call on the collection. If it fails (another process rebuilt
        it, say), open the collection again and try once more, but never
        rebuild it here: a collection now holding another build, or a second
        failure, is a VectorStoreError and this process searches in memory."""
        try:
            return fn()
        except Exception as first:
            try:
                self._col = self._open(None)
                return fn()
            except Exception as e:
                raise VectorStoreError(f"{type(first).__name__}: {str(first)[:160]}") from e

    def candidates(self, query: Sequence[float], n: int) -> list[tuple[int, float]]:
        """The index's own nearest n, by ChromaDB's distance, without the exact re-ordering."""
        self._check_width(query)
        r = self._col.query(query_embeddings=[list(query)], n_results=min(n, len(self.ids)),
                            include=["distances"])
        return sorted(((self._index[pid], 1.0 - float(d)) for pid, d in zip(r["ids"][0], r["distances"][0])),
                      key=lambda t: (-t[1], t[0]))

    def top(self, query: Sequence[float], n: int) -> list[tuple[int, float]]:
        if not self.ids or n <= 0:
            return []
        self._check_width(query)
        r = self._call(lambda: self._col.query(query_embeddings=[list(query)],
                                               n_results=min(n + self.margin, len(self.ids)),
                                               include=["embeddings"]))
        return _top(self._dots(query, r["ids"][0], r["embeddings"][0]), n)

    def scores(self, query: Sequence[float], indices: Iterable[int]) -> dict[int, float]:
        wanted = [self.ids[i] for i in indices]
        if not wanted:
            return {}
        self._check_width(query)
        r = self._call(lambda: self._col.get(ids=wanted, include=["embeddings"]))
        if sorted(r["ids"]) != sorted(wanted):
            raise VectorStoreError(f"asked the collection for {len(wanted)} vectors, got {len(r['ids'])}")
        return dict(self._dots(query, r["ids"], r["embeddings"]))


def apply_delta(directory: Path | str, upserts: Mapping[str, Sequence[float]], deletes: Sequence[str],
                sig: str, count: int, expected: str | None = None) -> bool:
    """Change a knowledge base's collection in place after an update: upsert
    the new and changed passages' vectors by id, delete the removed ids, and
    set the signature to the new passages', so the next open finds it fresh.
    The collection is never deleted, so a server holding it keeps working.
    False when there is no collection yet (the next open builds it)."""
    import fcntl

    import numpy as np
    from chromadb.errors import NotFoundError

    directory = Path(directory)
    if not directory.is_dir():
        return False
    client = _client(directory)
    with open(directory / ".dalil-build.lock", "w") as lock:
        deadline = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise VectorStoreError(f"another process is building {directory.name}") from None
                time.sleep(0.05)
        try:
            try:
                col = client.get_collection(COLLECTION, embedding_function=None)
            except NotFoundError:
                return False
            if expected is not None and (col.metadata or {}).get("dalil_signature") != expected:
                # Not at the previous passages: a delta would mix versions. Left
                # stale, so the next open rebuilds it from the current passages.
                col.modify(metadata={**(col.metadata or {}), "dalil_signature": "stale"})
                return False
            # Marked stale first, so an update cut short is rebuilt on the next open.
            col.modify(metadata={**(col.metadata or {}), "dalil_signature": "updating"})
            ids = list(upserts)
            for start in range(0, len(ids), ADD_BATCH):
                batch_ids = ids[start:start + ADD_BATCH]
                batch = np.asarray([upserts[i] for i in batch_ids], dtype=np.float64)
                norms = np.linalg.norm(batch, axis=1, keepdims=True)
                col.upsert(ids=batch_ids, embeddings=batch / np.where(norms == 0, 1.0, norms))
            if deletes:
                col.delete(ids=list(deletes))
            width = len(next(iter(upserts.values()))) if upserts else (col.metadata or {}).get("dalil_width", 0)
            ok = col.count() == count
            col.modify(metadata={"dalil_signature": sig if ok else "stale", "dalil_count": count,
                                 "dalil_width": width})
            return ok
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

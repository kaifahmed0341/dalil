"""Find the passages most likely to answer a question.

The baseline is Okapi BM25 over build/passages.jsonl, in pure Python with no
external service. Tokenising is deliberately simple:

* English: case-folded, split on anything that is not a letter or digit,
  common function words dropped, and stemmed with Snowball (Porter2) so that
  "visas" matches "visa" and "cancelled" matches "cancellation".
* Arabic: diacritics and tatweel stripped, the alef forms unified, final
  alef maqsura read as ya and ta marbuta as ha, Arabic-Indic digits read as
  ASCII, and a leading definite article (with و ب ف ك ل) removed.

Dense retrieval plugs in through the Embedder protocol. HybridRetriever takes
a lexical Retriever and an optional Embedder: with no embedder it returns the
BM25 hits unchanged, and with one it fuses BM25 and cosine rankings by
reciprocal rank. Callers depend only on ``.search(query, k) -> list[Hit]``,
so adding a model later is a change at the construction site, nowhere else.
See ``make_retriever``.
"""

from __future__ import annotations

import heapq
import math
import os
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import snowballstemmer

from dalil.chunk import read_jsonl

# --------------------------------------------------------------------------
# Tokenising

_AR_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_AR_FOLD = str.maketrans(
    {
        "\u0623": "\u0627",  # alef with hamza above
        "\u0625": "\u0627",  # alef with hamza below
        "\u0622": "\u0627",  # alef with madda
        "\u0671": "\u0627",  # alef wasla
        "\u0649": "\u064a",  # alef maqsura -> ya
        "\u0629": "\u0647",  # ta marbuta -> ha
        **{chr(0x0660 + i): str(i) for i in range(10)},
        **{chr(0x06F0 + i): str(i) for i in range(10)},
    }
)
_AR_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")
_WORD = re.compile(r"[^\W_]+")

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my no nor not now of off on once only or other our out over own same she should
    so some such than that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours don t s""".split()
) | frozenset(
    # Arabic function words, in the normalised form tokenize() compares:
    # alef forms unified, final alef maqsura as ya, ta marbuta as ha.
    _AR_MARKS.sub("", w).translate(_AR_FOLD) for w in
    """من في على إلى عن ما ماذا هل كم كيف متى أين لماذا أن إن أو و ثم قد لا لم لن هذا هذه ذلك تلك
    التي الذي الذين هو هي هم أنا نحن أنت لي لك له لها مع كل بعد قبل عند حتى إذا لو كان كانت يكون
    تكون أي بين ضمن عليه عليها فيه فيها منه منها""".split()
)


def normalise_arabic(text: str) -> str:
    """Strip diacritics and tatweel, unify alef forms, fold ya, ta marbuta and digits."""
    return _AR_MARKS.sub("", text).translate(_AR_FOLD)


_STEMMER = snowballstemmer.stemmer("english")


def stem_english(word: str) -> str:
    """Porter2 (Snowball) stem of an ASCII word; other words pass through.
    Applied to queries and passages alike, so "visas" meets "visa" and
    "cancelled" meets "cancellation"."""
    if not word.isascii() or not word.isalpha():
        return word
    return _STEMMER.stemWord(word)


def _arabic_stem(word: str) -> str:
    for prefix in _AR_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 2:
            return word[len(prefix) :]
    return word


def _is_arabic(word: str) -> bool:
    return "؀" <= word[0] <= "ۿ"


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Search terms of a text. stem=False keeps whole words (normalised only)."""
    text = normalise_arabic(unicodedata.normalize("NFKC", text).casefold())
    out = []
    for word in _WORD.findall(text):
        if word in STOPWORDS:
            continue
        if not stem:
            out.append(word)
        elif _is_arabic(word):
            out.append(_arabic_stem(word))
        else:
            out.append(stem_english(word))
    return out


# --------------------------------------------------------------------------
# Hits and the lexical retriever


@dataclass(frozen=True)
class Hit:
    passage_id: str
    doc_id: str
    page: int
    score: float
    heading: str | None
    text: str
    start: int
    end: int
    # Cosine similarity to the question from the dense side, 0 when it did not run.
    dense: float = 0.0
    kind: str = ""  # "pdf" or "html", from the passage record


@runtime_checkable
class Searcher(Protocol):
    """What callers depend on: any retriever, lexical, dense or hybrid."""

    def search(self, query: str, k: int = 8) -> list[Hit]: ...


class Retriever:
    """Okapi BM25 over passages. k1 and b are the usual defaults."""

    def __init__(self, passages: Sequence[Mapping[str, Any]], k1: float = 1.5, b: float = 0.75,
                 stem: bool = True):
        self.passages = [dict(p) for p in passages]
        self.k1, self.b, self.stem = k1, b, stem
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        for i, p in enumerate(self.passages):
            counts = Counter(tokenize(self.index_text(p), self.stem))
            self._lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((i, tf))
        n = len(self.passages)
        self._avg_len = (sum(self._lengths) / n) if n else 0.0
        self._idf = {
            term: math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for term, post in self._postings.items()
        }

    @staticmethod
    def index_text(passage: Mapping[str, Any]) -> str:
        """The text a passage is indexed under: its own text, plus its heading
        when the heading line is not already inside the passage."""
        text = passage.get("text") or ""
        heading = passage.get("heading") or ""
        return text if not heading or heading in text else f"{heading}\n{text}"

    @classmethod
    def from_jsonl(cls, path: Path | str, **kwargs: Any) -> "Retriever":
        return cls(read_jsonl(path), **kwargs)

    def __len__(self) -> int:
        return len(self.passages)

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score per passage index, for passages sharing a term with the query."""
        out: dict[int, float] = defaultdict(float)
        avg = self._avg_len or 1.0
        for term, qtf in Counter(tokenize(query, self.stem)).items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in self._postings[term]:
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self._lengths[i] / avg))
                out[i] += qtf * idf * norm
        return out

    def hit(self, i: int, score: float, dense: float = 0.0) -> Hit:
        p = self.passages[i]
        return Hit(
            passage_id=p["passage_id"], doc_id=p["doc_id"], page=int(p["page"]), score=float(score),
            heading=p.get("heading"), text=p["text"], start=int(p["start"]), end=int(p["end"]),
            dense=float(dense), kind=p.get("kind") or "",
        )

    def search(self, query: str, k: int = 8) -> list[Hit]:
        ranked = _top(self.scores(query).items(), k)
        return [self.hit(i, s) for i, s in ranked]


def _top(items: Iterable[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    """Highest score first; ties go to the earlier passage, so results are stable."""
    return heapq.nsmallest(k, items, key=lambda item: (-item[1], item[0]))


# --------------------------------------------------------------------------
# Dense hook


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into vectors. Implement this for a real model (an NVIDIA
    NIM embedding endpoint, a local model); nothing here depends on which."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

# An embedder may also define embed_query(text) and embed_passages(texts), for
# models that want different prefixes for queries and documents. The hybrid
# retriever uses them when they exist.


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class RetiredError(OSError):
    """A replaced version with no vectors loaded: its search uses keywords alone."""


class HybridRetriever:
    """BM25, optionally fused with dense similarity by reciprocal rank fusion.

    With embedder=None this is exactly the lexical retriever. With an embedder,
    each ranking keeps its top `pool`, and a passage scores
    sum(1 / (rrf_k + rank)) over the rankings it appears in. Hits come back in
    fused order, but Hit.score stays the BM25 score (0 for a passage only the
    dense side found), so thresholds on it, such as the drafters'
    weak-retrieval refusal, keep their meaning.

    The dense ranking comes from a vector store (dalil/vectors.py): "memory",
    every vector in a list compared in Python, or "chroma", a persistent
    ChromaDB collection in `store_dir`. Passage vectors are computed once (or
    passed in as `passage_vectors`); the ChromaDB collection is built from them
    only when it is missing or stale. When the collection fails while
    answering, the search moves to memory for good, and says so in
    search_status(). `last_search` holds which store answered the last search
    and how long each part took.
    """

    def __init__(self, lexical: Retriever, embedder: Embedder | None = None, *,
                 pool: int = 50, rrf_k: int = 60, batch_size: int = 64,
                 passage_vectors: Sequence[Sequence[float]] | None = None,
                 store: str = "memory", store_dir: Path | str | None = None):
        self.lexical = lexical
        self.embedder = embedder
        self.pool, self.rrf_k, self.batch_size = pool, rrf_k, batch_size
        if passage_vectors is not None and len(passage_vectors) != len(lexical):
            raise ValueError("passage_vectors must hold one vector per passage")
        if store not in ("memory", "chroma"):
            raise ValueError(f"store must be memory or chroma, not {store!r}")
        if store == "chroma" and store_dir is None:
            raise ValueError("a chroma store needs store_dir")
        self._vectors = [_unit(v) for v in passage_vectors] if passage_vectors is not None else None
        self.store = store
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self._index: Any = None
        self._index_lock = threading.Lock()
        self.dense_failures = 0
        self.store_failures = 0
        self.store_error = ""
        self.keywords_only = False  # the last search fell back to BM25
        self._retired = False  # replaced by a newer version: never open the store again
        self._local = threading.local()

    def _passage_vectors(self) -> list[Sequence[float]]:
        if self._vectors is None:
            assert self.embedder is not None
            texts = [Retriever.index_text(p) for p in self.lexical.passages]
            vectors: list[Sequence[float]] = []
            embed_passages = getattr(self.embedder, "embed_passages", None)
            if embed_passages is not None:
                vectors = list(embed_passages(texts))  # batches and caches itself
            else:
                for i in range(0, len(texts), self.batch_size):
                    vectors.extend(self.embedder.embed(texts[i : i + self.batch_size]))
            if len(vectors) != len(texts):
                raise ValueError("embedder returned the wrong number of vectors")
            self._vectors = [_unit(v) for v in vectors]
        return self._vectors

    @property
    def last_search(self) -> dict[str, Any]:
        """Which store answered this thread's last search, and how long each part took.
        Kept per thread, so a question answered at the same time cannot overwrite it."""
        return getattr(self._local, "info", {})

    @last_search.setter
    def last_search(self, info: dict[str, Any]) -> None:
        self._local.info = info

    def _signature(self, vectors: Sequence[Sequence[float]]) -> str:
        from dalil import vectors as vstore
        passages = self.lexical.passages
        width, digest = vstore.vector_digest(vectors)
        return vstore.signature([p["passage_id"] for p in passages], [Retriever.index_text(p) for p in passages],
                                model=str(getattr(self.embedder, "model", type(self.embedder).__name__)),
                                prefix=str(getattr(self.embedder, "passage_prefix", "")),
                                width=width, vectors=digest)

    def vector_index(self) -> Any:
        """The vector store, opened (and built if needed) on first use.

        An error from the embedder while getting the passage vectors propagates
        as it did before the store existed; any error from ChromaDB itself
        comes out as a VectorStoreError."""
        with self._index_lock:
            if self._index is None and self._retired:
                # Retired before its vectors were loaded: never open the store
                # (it now holds a newer version); answer by keywords.
                raise RetiredError("this version of the knowledge base was replaced")
            if self._index is None:
                from dalil import vectors as vstore
                vectors = self._passage_vectors()
                if self.store == "chroma":
                    assert self.store_dir is not None
                    try:
                        self._index = vstore.ChromaVectors(
                            self.store_dir, [p["passage_id"] for p in self.lexical.passages],
                            self._signature(vectors), lambda: vectors)
                    except vstore.VectorStoreError:
                        raise
                    except Exception as e:
                        raise vstore.VectorStoreError(f"{type(e).__name__}: {e}") from e
                else:
                    self._index = vstore.MemoryVectors(vectors, normalised=True)
            return self._index

    def retire(self) -> None:
        """Search this retriever's own vectors in memory from now on. The app
        calls it on the version being replaced, before the vector store is
        changed in place, so a question still running on it sees exactly the
        passages and vectors it started with."""
        from dalil import vectors as vstore
        with self._index_lock:
            self._retired = True
            if self._vectors is not None and (self._index is None or self._index.name != "memory"):
                self._index = vstore.MemoryVectors(self._vectors, normalised=True)

    def _fall_back(self, error: Exception) -> Any:
        """The vector store failed for good: search in memory from now on."""
        from dalil import vectors as vstore
        index = vstore.MemoryVectors(self._passage_vectors(), normalised=True)
        self.store_failures += 1
        self.store_error = f"{type(error).__name__}: {str(error)[:160]}"
        print(f"warning: vector store failed, searching in memory ({self.store_error})", file=sys.stderr)
        with self._index_lock:
            self._index = index
        return index

    def search(self, query: str, k: int = 8) -> list[Hit]:
        if self.embedder is None:
            return self.lexical.search(query, k)
        from dalil.vectors import QueryWidthError, VectorStoreError
        t0 = time.perf_counter()
        bm25 = self.lexical.scores(query)
        lexical = _top(bm25.items(), self.pool)
        t1 = time.perf_counter()
        embed_query = getattr(self.embedder, "embed_query", None)
        try:
            qvec = _unit(embed_query(query) if embed_query else self.embedder.embed([query])[0])
            t2 = time.perf_counter()
            try:
                index = self.vector_index()
                dense = index.top(qvec, self.pool)
            except VectorStoreError as e:
                index = self._fall_back(e)
                dense = index.top(qvec, self.pool)
            fused: dict[int, float] = defaultdict(float)
            for ranking in (lexical, dense):
                for rank, (i, _) in enumerate(ranking, start=1):
                    fused[i] += 1.0 / (self.rrf_k + rank)
            ranked = _top(fused.items(), k)
            cosine = dict(dense)
            missing = [i for i, _ in ranked if i not in cosine]
            if missing:
                try:
                    cosine.update(index.scores(qvec, missing))
                except VectorStoreError as e:
                    index = self._fall_back(e)
                    cosine.update(index.scores(qvec, missing))
            t3 = time.perf_counter()
        except QueryWidthError as e:
            # The embedder now returns vectors of another width: neither store
            # can rank them, so this question is answered from keywords.
            self.keywords_only = True
            self.last_search = {"store": "keywords", "reason": str(e), "ms": _ms(time.perf_counter() - t0)}
            return [self.lexical.hit(i, s) for i, s in _top(bm25.items(), k)]
        except OSError:
            # The embedding server went away or timed out: answer with BM25
            # alone rather than fail. A wrong reply still raises.
            self.dense_failures += 1
            self.keywords_only = True
            self.last_search = {"store": "keywords", "ms": _ms(time.perf_counter() - t0)}
            return [self.lexical.hit(i, s) for i, s in _top(bm25.items(), k)]
        self.keywords_only = False
        hits = [self.lexical.hit(i, bm25.get(i, 0.0), cosine[i]) for i, _ in ranked]
        t4 = time.perf_counter()
        self.last_search = {"store": index.name, "embed_ms": _ms(t2 - t1), "keyword_ms": _ms(t1 - t0),
                            "vector_ms": _ms(t3 - t2), "fusion_ms": _ms(t4 - t3), "ms": _ms(t4 - t0)}
        return hits

    def search_status(self) -> dict[str, Any]:
        """What the health endpoint and the reviewer screen say about the search."""
        n = len(self.lexical)
        if self.embedder is None:
            return {"store": "keywords", "vectors": 0, "label": "Search: keywords only"}
        if self.keywords_only:
            return {"store": "keywords", "vectors": 0,
                    "label": "Search: keywords only, the embedding server did not answer the last search"}
        if self._index is None:
            return {"store": self.store, "vectors": n, "label": "Search: vector store not opened yet"}
        if self._index.name == "chroma":
            label = f"Search: keywords and vector database (ChromaDB), {n:,} vectors"
        else:
            label = f"Search: keywords and vectors in memory, {n:,} vectors"
            if self.store_error:
                label += " (the vector database failed)"
        return {"store": self._index.name, "vectors": n, "label": label,
                **({"error": self.store_error} if self.store_error else {})}

    def similarity(self, a: str, b: str) -> float | None:
        """Cosine similarity of two texts by the dense model, or None without one.
        The checker uses it for a claim in one language citing a source in another."""
        sims = self.similarities(a, [b])
        return sims[0] if sims else None

    def similarities(self, a: str, bs: Sequence[str]) -> list[float] | None:
        """similarity(a, b) for each b, in one call to the model; None without one."""
        if self.embedder is None or not bs:
            return None
        qp = getattr(self.embedder, "query_prefix", "")
        pp = getattr(self.embedder, "passage_prefix", "")
        try:
            vectors = self.embedder.embed([qp + a, *(pp + b for b in bs)])
        except (OSError, ValueError):
            return None
        return [_cosine(vectors[0], v) for v in vectors[1:]]


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 2)


def make_retriever(path: Path | str, embedder: Embedder | None = None,
                   store: str | None = None) -> Searcher:
    """The one place callers get a retriever from.

    With DALIL_EMBED_URL set and its server answering, BM25 is fused with
    dense similarity; otherwise this is BM25 alone. The vectors live where
    DALIL_VECTOR_STORE says (dalil/vectors.py): a ChromaDB collection for this
    passages file under build/vectors/, or memory. Callers keep calling
    ``.search(query, k)`` unchanged.
    """
    from dalil import vectors as vstore
    chosen = store or vstore.resolve()  # raises at once for chroma without the package
    if embedder is None and os.environ.get("DALIL_EMBED_URL"):
        from dalil.embed import HTTPEmbedder
        candidate = HTTPEmbedder()
        embedder = candidate if candidate.available() else None
    return HybridRetriever(Retriever.from_jsonl(path), embedder, store=chosen,
                           store_dir=vstore.store_dir(path) if chosen == "chroma" else None)

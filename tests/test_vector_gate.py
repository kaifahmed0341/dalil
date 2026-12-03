"""The exactness gate on the real knowledge bases: for every evaluation
question, ChromaDB's top 50 passages are the in-memory search's top 50, in
the same order, ties aside.

Questions: eval/citations.jsonl, every scenario file under eval/scenarios/,
the seven ITU scenarios in English and Arabic (scripts/run_itu_scenarios.py),
all over the UAE passages, and kb/uk/scenarios.json over the UK passages.

Runs when chromadb is installed and the knowledge base's passages and cached
passage embeddings are on this machine (build/ is git-ignored). Question
vectors are cached in build/vector-gate/; a question not cached yet needs the
embedding server (DALIL_EMBED_URL), and without it the test is skipped. With
the vectors cached the test needs nothing running and is deterministic.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from dalil import vectors as v
from dalil.chunk import read_jsonl
from dalil.embed import CACHE_DIR, HTTPEmbedder
from dalil.retrieve import Retriever, _unit

ROOT = Path(__file__).resolve().parent.parent
QUERY_CACHE = ROOT / "build" / "vector-gate" / "queries.json"
TIE = 1e-6
TOP = 50

pytestmark = pytest.mark.skipif(not v.chroma_installed(), reason="chromadb not installed (uv sync --extra itu)")


def itu_questions() -> list[str]:
    spec = importlib.util.spec_from_file_location("run_itu_scenarios", ROOT / "scripts" / "run_itu_scenarios.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)  # its dataclasses look their module up
    spec.loader.exec_module(mod)
    return [q for language in ("en", "ar") for key, q in mod.QUESTIONS[language].items() if key != "S7.note"]


def scenario_questions(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for s in data.get("scenarios", []):
        out += [q for q in [s.get("question"), *(step.get("question") for step in s.get("steps", []))] if q]
    return out


def gate_questions() -> dict[str, tuple[Path, list[str]]]:
    uae = [json.loads(line)["question"] for line in (ROOT / "eval" / "citations.jsonl").read_text("utf-8").splitlines()
           if line.strip()]
    for f in sorted((ROOT / "eval" / "scenarios").glob("*.json")):
        uae += scenario_questions(f)
    uae += itu_questions()
    return {
        "uae": (ROOT / "build" / "passages.jsonl", uae),
        "uk": (ROOT / "kb" / "uk" / "index" / "passages.jsonl", scenario_questions(ROOT / "kb" / "uk" / "scenarios.json")),
    }


def query_vectors(embedder: HTTPEmbedder, questions: list[str]) -> dict[str, list[float]]:
    cache = json.loads(QUERY_CACHE.read_text("utf-8")) if QUERY_CACHE.is_file() else {}
    key = lambda q: hashlib.sha256(f"{embedder.model}\n{embedder.query_prefix}{q}".encode("utf-8")).hexdigest()
    missing = [q for q in dict.fromkeys(questions) if key(q) not in cache]
    if missing:
        if not os.environ.get("DALIL_EMBED_URL") or not embedder.available():
            pytest.skip(f"{len(missing)} question vectors not cached and no embedding server (DALIL_EMBED_URL)")
        for q in missing:
            cache[key(q)] = embedder.embed_query(q)
        QUERY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = QUERY_CACHE.with_name(f".{QUERY_CACHE.name}.{os.getpid()}")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(QUERY_CACHE)  # atomic, so a run reading it at the same time never sees half a file
    return {q: cache[key(q)] for q in questions}


def passage_vectors(embedder: HTTPEmbedder, passages: list[dict]) -> list[list[float]]:
    cache = json.loads(embedder.cache_file.read_text("utf-8")) if embedder.cache_file.is_file() else {}
    keys = [hashlib.sha256((embedder.passage_prefix + Retriever.index_text(p)).encode("utf-8")).hexdigest()
            for p in passages]
    if not all(k in cache for k in keys):
        pytest.skip("passage embeddings are not all cached in build/embeddings/")
    return [cache[k] for k in keys]


def same_order(got: list[tuple[int, float]], exact: list[tuple[int, float]], score: dict[int, float]) -> bool:
    """Equal lists, or lists that differ only where the exact scores are tied."""
    return len(got) == len(exact) and all(
        a == b or abs(score[a] - score[b]) <= TIE for (a, _), (b, _) in zip(got, exact))


@pytest.mark.parametrize("kb", ["uae", "uk"])
def test_chroma_top_50_equals_exact_top_50(kb, tmp_path):
    passages_path, questions = gate_questions()[kb]
    if not passages_path.is_file() or not (CACHE_DIR / "nemotron-embed.json").is_file():
        pytest.skip(f"no {passages_path.relative_to(ROOT)} or embedding cache on this machine")
    embedder = HTTPEmbedder(model="nemotron-embed")
    passages = read_jsonl(passages_path)
    vecs = passage_vectors(embedder, passages)
    qvecs = query_vectors(embedder, questions)
    mem = v.MemoryVectors(vecs)
    ids = [p["passage_id"] for p in passages]
    store = v.ChromaVectors(tmp_path / kb, ids, "gate", lambda: vecs)
    failures = []
    for q in questions:
        qv = _unit(qvecs[q])
        exact = mem.top(qv, TOP)
        score = mem.scores(qv, range(len(ids)))
        for name, got in (("shipped", store.top(qv, TOP)), ("index alone", store.candidates(qv, TOP))):
            if not same_order(got, exact, score):
                failures.append((name, q[:60]))
    assert not failures, f"{len(failures)} of {len(questions)} questions differ: {failures[:5]}"
    print(f"{kb}: {len(questions)} questions, ChromaDB top {TOP} identical to the exact top {TOP}")

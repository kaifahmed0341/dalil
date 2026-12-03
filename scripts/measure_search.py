"""How long a search takes, in memory and in ChromaDB.

    DALIL_EMBED_URL=http://127.0.0.1:8792/v1 uv run --extra itu python scripts/measure_search.py \
        [--passages build/passages.jsonl] [--sizes 10000,100000] [--queries 3] [--skip-synthetic] \
        [--store-dir FOLDER]

Part 1, the real knowledge base: every question in eval/citations.jsonl is
searched once to warm up, then once more with each store, and the script
prints the median and 90th percentile of each part of the search: embedding
the question (the embedding server), keyword search (BM25), vector search and
fusion. The ChromaDB store is built in a temporary folder and deleted
afterwards, so the script never touches a running server's store under
build/vectors/; --store-dir names another folder to use and keep.

Part 2, SYNTHETIC: random unit vectors of the same width as the model's, at
each size in --sizes, and the vector search alone. These vectors are random
numbers, not passages. They show where a vector database starts to matter,
not how Dalil answers. The in-memory search runs over blocks of 10,000
vectors and adds the times, because 100,000 vectors as Python lists would
take about 6 GB; the loop is the same code and its cost is linear in the
number of vectors. The ChromaDB collection is built in a temporary folder,
with ChromaDB's default graph settings (see SYNTHETIC_BUILD), and deleted
afterwards. Prints timings and counts only, never document text.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dalil import vectors as vstore  # noqa: E402
from dalil.retrieve import HybridRetriever, Retriever, _unit  # noqa: E402

print = functools.partial(print, flush=True)  # noqa: A001  progress shows in a log
BLOCK = 10_000
# Synthetic collections are built with ChromaDB's default graph settings: with
# Dalil's own (ef_construction 400, 32 neighbours) building 100,000 vectors
# 2,048 wide did not finish in 20 minutes of CPU time on a laptop. Searches use Dalil's ef_search either way.
SYNTHETIC_BUILD = {"ef_construction": 100, "max_neighbors": 16}


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def real(passages: Path, questions: list[str], store_dir: Path) -> None:
    from dalil.embed import HTTPEmbedder

    embedder = HTTPEmbedder()
    if not embedder.available():
        sys.exit(f"error: no embedding server answers at {embedder.url}; set DALIL_EMBED_URL")
    lexical = Retriever.from_jsonl(passages)
    stores = {"memory": HybridRetriever(lexical, embedder, store="memory")}
    if vstore.chroma_installed():
        stores["chroma"] = HybridRetriever(lexical, embedder, store="chroma",
                                           store_dir=store_dir)
    else:
        print("chromadb is not installed; measuring memory only (uv sync --extra itu)")
    for name, retriever in stores.items():
        started = time.perf_counter()
        retriever.vector_index()
        print(f"{name}: store ready in {time.perf_counter() - started:.2f} s"
              + (" (built)" if getattr(retriever.vector_index(), "rebuilt", False) else ""))
        for q in questions:
            retriever.search(q, 8)  # warm up: the question's vector, caches
    print(f"\nReal knowledge base: {passages.relative_to(ROOT) if passages.is_relative_to(ROOT) else passages}, "
          f"{len(lexical):,} passages, {len(questions)} questions, milliseconds, median / 90th percentile")
    print(f"{'store':<8} {'embed question':>16} {'keywords':>12} {'vectors':>12} {'fusion':>12} {'whole search':>14}")
    for name, retriever in stores.items():
        parts: dict[str, list[float]] = {k: [] for k in ("embed_ms", "keyword_ms", "vector_ms", "fusion_ms", "ms")}
        for q in questions:
            retriever.search(q, 8)
            assert retriever.last_search["store"] == name, retriever.last_search
            for k in parts:
                parts[k].append(retriever.last_search[k])
        cells = [f"{statistics.median(parts[k]):.1f} / {pct(parts[k], 0.9):.1f}" for k in parts]
        print(f"{name:<8} {cells[0]:>16} {cells[1]:>12} {cells[2]:>12} {cells[3]:>12} {cells[4]:>14}")


def synthetic(sizes: list[int], dim: int, queries: int) -> None:
    import numpy as np

    rng = np.random.default_rng(20261203)
    print(f"\nSYNTHETIC random vectors, {dim} wide, vector search alone, top 50, milliseconds per search")
    print(f"{'vectors':>9} {'memory':>12} {'chroma':>12} {'chroma build s':>15} {'exact top 50 found':>19} {'same order':>11}")
    for size in sizes:
        qs = [_unit(rng.standard_normal(dim).tolist()) for _ in range(queries)]
        # Memory: the same loop as in dalil/vectors.py, a block at a time.
        exact: list[list[tuple[int, float]]] = [[] for _ in qs]
        memory_ms = [0.0] * len(qs)
        blocks = []
        for start in range(0, size, BLOCK):
            block = rng.standard_normal((min(BLOCK, size - start), dim)).astype(np.float32)
            blocks.append(block)
            mem = vstore.MemoryVectors(block.tolist())
            for j, q in enumerate(qs):
                t = time.perf_counter()
                found = mem.top(q, 50)
                memory_ms[j] += (time.perf_counter() - t) * 1000
                exact[j] = vstore._top(exact[j] + [(start + i, s) for i, s in found], 50)
            del mem
        chroma_ms, build_s, recall, same = float("nan"), float("nan"), "n/a", "n/a"
        if vstore.chroma_installed():
            folder = Path(tempfile.mkdtemp(prefix="dalil-synthetic-"))
            try:
                ids = [f"s{i}" for i in range(size)]
                t = time.perf_counter()
                store = vstore.ChromaVectors(folder, ids, f"synthetic-{size}",
                                             lambda: np.concatenate(blocks), construction=SYNTHETIC_BUILD)
                build_s = time.perf_counter() - t
                times, equal, found = [], 0, 0
                for j, q in enumerate(qs):
                    t = time.perf_counter()
                    got = store.top(q, 50)
                    times.append((time.perf_counter() - t) * 1000)
                    equal += [i for i, _ in got] == [i for i, _ in exact[j]]
                    found += len({i for i, _ in got} & {i for i, _ in exact[j]})
                chroma_ms = statistics.median(times)
                recall, same = f"{found / len(qs) / 50:.0%}", f"{equal} of {len(qs)}"
            finally:
                vstore._CLIENTS.pop(str(folder.resolve()), None)
                shutil.rmtree(folder, ignore_errors=True)
        print(f"{size:>9,} {statistics.median(memory_ms):>12.1f} {chroma_ms:>12.1f} {build_s:>15.1f} {recall:>19} {same:>11}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--passages", type=Path, default=ROOT / "build" / "passages.jsonl")
    ap.add_argument("--questions", type=Path, default=ROOT / "eval" / "citations.jsonl")
    ap.add_argument("--sizes", default="10000,100000")
    ap.add_argument("--queries", type=int, default=3, help="synthetic searches per size")
    ap.add_argument("--store-dir", type=Path, help="ChromaDB folder for the real knowledge base "
                    "(default: a temporary folder, deleted afterwards)")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    dim = 2048
    if not args.skip_real:
        questions = [json.loads(line)["question"] for line in args.questions.read_text("utf-8").splitlines()
                     if line.strip()]
        temp = None if args.store_dir else Path(tempfile.mkdtemp(prefix="dalil-measure-"))
        try:
            real(args.passages.resolve(), questions, args.store_dir or temp)
        finally:
            if temp is not None:
                vstore._CLIENTS.pop(str(temp.resolve()), None)
                shutil.rmtree(temp, ignore_errors=True)
        from dalil.embed import HTTPEmbedder
        dim = len(HTTPEmbedder().embed_query("width"))
    if not args.skip_synthetic:
        synthetic([int(s) for s in args.sizes.split(",") if s], dim, args.queries)


if __name__ == "__main__":
    main()

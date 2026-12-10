"""Retrieval evaluation: does the right page come back for each question?

Ingests eval/corpus/*.pdf into a throw-away index with the real embedding model, then for every
question in questions.json reports:
  hit@1, hit@k  - the expected (file, page) is rank 1 / within the top k   (cutoff ignored)
  MRR           - mean reciprocal rank of the expected page
  rejection     - unanswerable questions for which NOTHING passes retrieval.max_distance
                  (i.e. the app would answer "I couldn't find that" without calling the LLM)

No LLM is involved, so it is fast, deterministic and free.

    python eval/run_eval.py                      # defaults from config.yaml
    python eval/run_eval.py --k 3 --chunk-size 500 --chunk-overlap 80
    python eval/run_eval.py --min-hit-rate 0.9   # non-zero exit below threshold (for CI)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.embeddings import Embedder, FastEmbedder  # noqa: E402
from app.ingest import ingest_pdf  # noqa: E402
from app.retrieve import Retriever  # noqa: E402
from app.store import VectorStore  # noqa: E402

HERE = Path(__file__).parent


def rank_of(hits, filename: str, page: int) -> int | None:
    """1-based rank of the first hit on (filename, page), else None."""
    for i, h in enumerate(hits, 1):
        if h.chunk.filename == filename and h.chunk.page == page:
            return i
    return None


def score(answerable_ranks: list[int | None], k: int) -> dict:
    n = len(answerable_ranks) or 1
    return {
        "hit@1": sum(r == 1 for r in answerable_ranks) / n,
        f"hit@{k}": sum(r is not None and r <= k for r in answerable_ranks) / n,
        "mrr": sum(1 / r for r in answerable_ranks if r) / n,
    }


def run(embedder: Embedder, k: int, cfg, max_distance: float, corpus: Path, questions: dict) -> dict:
    store = VectorStore(tempfile.mkdtemp(prefix="pagewise-eval-"))
    for pdf in sorted(corpus.glob("*.pdf")):
        ingest_pdf(pdf.read_bytes(), pdf.name, cfg, embedder, store)
    retriever = Retriever(store, embedder, k, float("inf"))  # rank everything; cutoff applied below

    ranks, misses, good_dists = [], [], []
    for item in questions["answerable"]:
        hits = retriever.retrieve(item["q"])
        r = rank_of(hits, item["file"], item["page"])
        ranks.append(r)
        if r is not None:
            good_dists.append(hits[r - 1].distance)  # distance of the correct page
        if r is None or r > 1:
            got = [(h.chunk.filename, h.chunk.page, round(h.distance, 3)) for h in hits[:3]]
            misses.append((item["q"], (item["file"], item["page"]), r, got))

    rejected, leaks, bad_dists = 0, [], []
    for q in questions["unanswerable"]:
        best = retriever.retrieve(q)
        bad_dists.append(best[0].distance)
        passing = [h for h in best if h.distance <= max_distance]
        if passing:
            leaks.append((q, round(passing[0].distance, 3)))
        else:
            rejected += 1

    result = score(ranks, k)
    result["rejection"] = rejected / (len(questions["unanswerable"]) or 1)
    # Cutoff guidance: any max_distance between these two separates the sets perfectly.
    result["worst_relevant_dist"] = max(good_dists, default=0.0)
    result["best_irrelevant_dist"] = min(bad_dists, default=1.0)
    result["_misses"], result["_leaks"] = misses, leaks
    result["_n"] = (len(ranks), len(questions["unanswerable"]))
    return result


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=s.retrieval.top_k)
    ap.add_argument("--chunk-size", type=int, default=s.ingest.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=s.ingest.chunk_overlap)
    ap.add_argument("--max-distance", type=float, default=s.retrieval.max_distance)
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus")
    ap.add_argument("--questions", type=Path, default=HERE / "questions.json")
    ap.add_argument("--min-hit-rate", type=float, default=0.0, help="fail (exit 1) if hit@k is lower")
    ap.add_argument("--json", action="store_true", help="print machine-readable results")
    args = ap.parse_args()

    cfg = s.ingest.model_copy(update={"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap})
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    res = run(FastEmbedder(s.embeddings.model), args.k, cfg, args.max_distance, args.corpus, questions)

    hit_k = res[f"hit@{args.k}"]
    if args.json:
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=2))
    else:
        n_ans, n_unans = res["_n"]
        print(f"\nPagewise retrieval eval  (k={args.k}, chunk={args.chunk_size}/{args.chunk_overlap}, "
              f"max_distance={args.max_distance})")
        print(f"  answerable questions   : {n_ans}")
        print(f"  hit@1                  : {res['hit@1']:.1%}")
        print(f"  hit@{args.k:<2}                 : {hit_k:.1%}")
        print(f"  MRR                    : {res['mrr']:.3f}")
        print(f"  unanswerable rejected  : {res['rejection']:.1%}  ({n_unans} questions)")
        print(f"  farthest correct page  : {res['worst_relevant_dist']:.3f}")
        print(f"  nearest irrelevant hit : {res['best_irrelevant_dist']:.3f}"
              "   (pick max_distance between these two)")
        for q, want, rank, got in res["_misses"]:
            print(f"\n  MISS rank={rank}: {q}\n    expected {want}\n    top3 {got}")
        for q, dist in res["_leaks"]:
            print(f"\n  NOT REJECTED (dist {dist}): {q}")
    return 0 if hit_k >= args.min_hit_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())

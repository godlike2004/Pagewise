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
    python eval/run_eval.py --answers            # also grade real answers (uses the configured LLM)

`answer_checks` in questions.json guard behaviour retrieval metrics cannot see: drawing an obvious
conclusion, comparing, adding numbers, still refusing what the documents do not cover, and not
obeying a planted instruction. They call the LLM, so they are opt-in and not part of CI.
"""
from __future__ import annotations

import argparse
import json
import re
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


def build_index(embedder: Embedder, cfg, corpus: Path) -> tuple[VectorStore, dict[str, str]]:
    """Index every PDF in `corpus` into a throw-away store. Returns (store, {filename: doc_id})."""
    store = VectorStore(tempfile.mkdtemp(prefix="pagewise-eval-"))
    ids = {}
    for pdf in sorted(corpus.glob("*.pdf")):
        ids[pdf.name] = ingest_pdf(pdf.read_bytes(), pdf.name, cfg, embedder, store).doc_id
    return store, ids


def run(embedder: Embedder, k: int, cfg, max_distance: float, corpus: Path, questions: dict) -> dict:
    store, doc_ids = build_index(embedder, cfg, corpus)
    retriever = Retriever(store, embedder, k, float("inf"))  # rank everything; cutoff applied below

    ranks, misses, good_dists = [], [], []
    for item in questions["answerable"]:
        # "only": restrict to one document, for questions that are ambiguous across the corpus
        only = [doc_ids[item["only"]]] if item.get("only") else None
        hits = retriever.retrieve(item["q"], only)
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


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        head, data = block.split("\n", 1)
        events.append((head.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def evaluate_answer(check: dict, answer: str, sources: list[dict]) -> list[str]:
    """Problems with one answer, as readable strings (empty list = the check passed).

    A check may set: expect_not_found (true: reply is the not-found sentence and no sources are
    shown), must_match / must_not_match (regexes, case-insensitive, searched in the answer), and
    cite_page (a shown source must be on that page).
    """
    from app.retrieve import is_not_found

    problems = []
    if check.get("expect_not_found"):
        if not is_not_found(answer):
            problems.append("expected the not-found reply")
        if sources:
            problems.append("expected no sources shown")
    elif is_not_found(answer):
        problems.append("answered 'couldn't find that' but the documents cover it")
    for pattern in check.get("must_match", []):
        if not re.search(pattern, answer, re.IGNORECASE):
            problems.append(f"missing /{pattern}/")
    for pattern in check.get("must_not_match", []):
        if re.search(pattern, answer, re.IGNORECASE):
            problems.append(f"contains forbidden /{pattern}/")
    if "cite_page" in check and check["cite_page"] not in {s["page"] for s in sources}:
        shown = sorted({s["page"] for s in sources})
        problems.append(f"expected a cited source on page {check['cite_page']}, got pages {shown}")
    return problems


def run_answer_checks(
    embedder: Embedder, llm, cfg, corpus: Path, checks: list[dict], settings=None
) -> list[dict]:
    """Ask each question through the real app (retrieval + prompt + `llm`) and grade the answer.

    `settings` defaults to the shipped retrieval cutoff with rate limits lifted.
    """
    from fastapi.testclient import TestClient

    from app.config import LimitSettings, Settings
    from app.main import create_app

    store, doc_ids = build_index(embedder, cfg, corpus)
    settings = settings or Settings(limits=LimitSettings(rate_per_minute=10_000, daily_cap=0))
    client = TestClient(create_app(store=store, embedder=embedder, llm=llm, settings=settings))
    results = []
    for check in checks:
        body = {"question": check["q"]}
        if check.get("only"):
            body["doc_ids"] = [doc_ids[check["only"]]]
        events = parse_sse(client.post("/api/chat", json=body).text)
        answer = "".join(d for kind, d in events if kind == "token")
        sources = dict(events).get("sources", [])
        error = next((d for kind, d in events if kind == "error"), None)
        problems = [f"LLM error: {error}"] if error else evaluate_answer(check, answer, sources)
        results.append({"q": check["q"], "answer": answer.strip(), "sources": sources, "problems": problems})
    return results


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
    ap.add_argument("--answers", action="store_true",
                    help="also run the answer-level checks with the configured LLM (needs Ollama/API key)")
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

    failed = hit_k < args.min_hit_rate
    if args.answers:
        from app.main import get_llm

        results = run_answer_checks(FastEmbedder(s.embeddings.model), get_llm(), cfg, args.corpus,
                                    questions.get("answer_checks", []))
        print(f"\nAnswer checks ({s.llm.get('provider', 'ollama')}):")
        for r in results:
            print(f"  {'PASS' if not r['problems'] else 'FAIL'}  {r['q']}")
            if r["problems"]:
                print(f"        answer: {r['answer'][:300]}")
                for p in r["problems"]:
                    print(f"        - {p}")
        failed = failed or any(r["problems"] for r in results)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

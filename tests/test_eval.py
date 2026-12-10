"""The eval harness itself: metric maths, plus a smoke run of the whole pipeline offline."""
import importlib.util
import json
from pathlib import Path

from conftest import KeywordEmbedder

from app.config import IngestSettings

EVAL_DIR = Path(__file__).parent.parent / "eval"
spec = importlib.util.spec_from_file_location("run_eval", EVAL_DIR / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


def test_score_metrics():
    s = run_eval.score([1, 2, None, 6], k=5)
    assert s["hit@1"] == 0.25
    assert s["hit@5"] == 0.5  # ranks 1 and 2 are within k; None and 6 are not
    assert abs(s["mrr"] - (1 + 0.5 + 0 + 1 / 6) / 4) < 1e-9


def test_questions_file_is_well_formed_and_points_at_real_pages():
    q = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    corpus = {p.name for p in (EVAL_DIR / "corpus").glob("*.pdf")}
    assert len(q["answerable"]) >= 20 and q["unanswerable"]
    for item in q["answerable"]:
        assert item["file"] in corpus and item["page"] >= 1 and item["q"].endswith(("?", "."))


def test_pipeline_runs_offline_and_finds_most_pages():
    q = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    cfg = IngestSettings(chunk_size=800, chunk_overlap=120)
    res = run_eval.run(KeywordEmbedder(), 5, cfg, 0.74, EVAL_DIR / "corpus", q)
    assert res["hit@5"] >= 0.8  # even a crude lexical embedder should clear this on this corpus
    assert 0.0 <= res["rejection"] <= 1.0  # value depends on the embedder; real one is in run_eval.py

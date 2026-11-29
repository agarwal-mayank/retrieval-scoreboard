"""Level 6: time every local step and work out cost per 1,000 queries.

Run from the repo root (Ollama running):

    uv run python scripts/measure_latency.py

Times each step of each local method on exam v2 (60 questions) and WixQA
(400), one span per step per question, written to runs/traces/. Claude Haiku
steps aren't re-run (that would cost money): their per-question time and cost
come from the logged runs in runs/results/. Writes runs/results/latency_cost.json.
"""

import json
from pathlib import Path

from scoreboard.embeddings import OllamaEmbedder, load_or_build_article_vectors
from scoreboard.fusion import rrf
from scoreboard.keyword_search import BM25Index
from scoreboard.report import load_jsonl
from scoreboard.tracing import Tracer
from scoreboard.vector_search import top_k
from scoreboard.wixqa import load_wixqa


def time_local_steps(name, articles, questions, cache_dir):
    tracer = Tracer(f"runs/traces/{name}.jsonl")
    embedder = OllamaEmbedder()
    vectors = load_or_build_article_vectors(embedder, articles, cache_dir)
    bm25 = BM25Index(articles)
    for q in questions:
        with tracer.span("embed_query", question=q["id"]):
            v = embedder.embed_queries([q["question"]])[0]
        with tracer.span("vector_top20", question=q["id"]):
            vector_ranking = top_k(v, vectors, k=20)
        with tracer.span("bm25_top20", question=q["id"]):
            keyword_ranking = bm25.top_k(q["question"], k=20)
        with tracer.span("rrf_fusion", question=q["id"]):
            rrf([vector_ranking, keyword_ranking], weights=[0.7, 0.3])
    return tracer.latency_summary()


def logged(name):
    path = Path(f"runs/results/{name}.json")
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding="utf-8"))["summary"]
    n = s["overall"]["questions"]
    cost = s.get("usage", {}).get("cost_usd", 0.0)
    return {"seconds_per_question": s.get("avg_seconds_per_question"), "cost_per_1k_usd": round(cost / n * 1000, 3)}


report = {
    "v2_local_steps_ms": time_local_steps("v2", load_jsonl("data/articles.jsonl"), load_jsonl("data/questions_v2.jsonl"), "runs/embeddings"),
}
wix_articles, wix_questions = load_wixqa()
report["wixqa_local_steps_ms"] = time_local_steps("wixqa", wix_articles, wix_questions, "runs/embeddings/wixqa")
report["rerank_logged"] = {
    name: logged(name)
    for name in ["rerank_qwen2.5-7b_v2", "rerank_haiku_v2", "rerank_qwen2.5-7b_wixqa", "rerank_haiku_wixqa", "rerank_haiku_hybrid_wixqa"]
}
answers = Path("runs/results/answers/summary.json")
if answers.exists():
    usage = json.loads(answers.read_text(encoding="utf-8"))["usage"]
    report["answer_and_judge_cost_per_1k_usd"] = round(usage["cost_usd"] / 200 * 1000, 3)  # 200 questions in the Level 5 run

Path("runs/results/latency_cost.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))

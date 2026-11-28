"""Level 5: answer with citations, check citations, judge faithfulness, test abstention.

Run from the repo root (API key in .env; Ollama running for the unanswerable set):

    uv run --env-file .env python scripts/run_answers.py

Uses the best saved rankings (no new search for the exams): v1/v2 from vector +
Haiku rerank, WixQA (a seeded sample of 100) from hybrid 70/30 + Haiku rerank.
The unanswerable questions get vector search's top 5 over the 200 articles.
Prints a cost estimate first and stops if the US$1 budget would be passed.
"""

import json
import random
from pathlib import Path

from scoreboard.answer import ANSWER_PROMPT, JUDGE_PROMPT, HaikuWriter, answer_and_judge, numbered, summarise
from scoreboard.embeddings import OllamaEmbedder, load_or_build_article_vectors
from scoreboard.report import load_jsonl
from scoreboard.rerank import check_haiku_budget, record_spend
from scoreboard.scoring import relevant_set
from scoreboard.vector_search import top_k
from scoreboard.wixqa import load_wixqa

articles = load_jsonl("data/articles.jsonl")
by_id = {a["id"]: a for a in articles}


def saved(name):
    return json.load(open(f"runs/results/{name}.json", encoding="utf-8"))["results"]


sets = []  # (name, questions, {qid: top-5 articles}, answerable)
for exam, path, run in [("v1", "data/questions.jsonl", "rerank_haiku_v1"), ("v2", "data/questions_v2.jsonl", "rerank_haiku_v2")]:
    qs = load_jsonl(path)
    ranked = saved(run)
    sets.append((exam, qs, {q["id"]: [by_id[i] for i in ranked[q["id"]][:5]] for q in qs}, True))

unanswerable = load_jsonl("data/unanswerable.jsonl")
embedder = OllamaEmbedder()
vectors = load_or_build_article_vectors(embedder, articles, "runs/embeddings")
query_vectors = embedder.embed_queries([q["question"] for q in unanswerable])
sets.append(("unanswerable", unanswerable, {q["id"]: [by_id[i] for i in top_k(v, vectors, k=5)] for q, v in zip(unanswerable, query_vectors)}, False))

wix_articles, wix_questions = load_wixqa()
wix_by_id = {a["id"]: a for a in wix_articles}
sample = random.Random(2026).sample(wix_questions, 100)
wix_ranked = saved("rerank_haiku_hybrid_wixqa")
sets.append(("wixqa_sample", sample, {q["id"]: [wix_by_id[i] for i in wix_ranked[q["id"]][:5]] for q in sample}, True))

# Cost guard: every answer prompt, plus a judge prompt of similar size for each.
prompts = [ANSWER_PROMPT.format(question=q["question"], articles=numbered(shortlists[q["id"]])) for _, qs, shortlists, _ in sets for q in qs]
check_haiku_budget(prompts * 2)

writer = HaikuWriter()
out = Path("runs/results/answers")
out.mkdir(parents=True, exist_ok=True)
summaries = {}
try:
    for name, qs, shortlists, answerable in sets:
        records = []
        for q in qs:
            relevant = relevant_set(q) if answerable else set()
            record = answer_and_judge(writer, q["question"], shortlists[q["id"]], relevant)
            records.append({"id": q["id"], "type": q.get("type", "unanswerable"), **record})
        summaries[name] = summarise(records, answerable)
        (out / f"{name}.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{name}: {json.dumps({k: round(v, 3) for k, v in summaries[name].items()})}", flush=True)
finally:
    record_spend(writer.cost)

summaries["usage"] = {"input_tokens": writer.input_tokens, "output_tokens": writer.output_tokens, "cost_usd": round(writer.cost, 4)}
(out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
print(f"Haiku usage: {writer.input_tokens:,} input, {writer.output_tokens:,} output tokens, ${writer.cost:.4f}")

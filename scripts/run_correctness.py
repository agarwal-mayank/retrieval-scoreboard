"""Bonus: grade the saved WixQA answers against WixQA's expert answers.

Run from the repo root (API key in .env):

    uv run --env-file .env python scripts/run_correctness.py

Reuses runs/results/answers/wixqa_sample.json (no new answers). "I don't know"
answers aren't sent to the judge. Prints a worst-case cost estimate first and
stops if the project total would pass the US$1 budget.
"""

import json

from scoreboard.correctness import (
    CORRECTNESS_PROMPT,
    MAX_REPLY_TOKENS,
    SonnetJudge,
    judge_correctness,
    sonnet_cost,
    summarise_verdicts,
)
from scoreboard.rerank import HAIKU_BUDGET, HAIKU_TOKENIZER_FACTOR, record_spend, spent_so_far
from scoreboard.wixqa import load_wixqa, read_jsonl

_, questions = load_wixqa()
rows = read_jsonl("runs/wixqa/expertwritten.jsonl") + read_jsonl("runs/wixqa/simulated.jsonl")
by_id = {q["id"]: (q["question"], r["answer"]) for q, r in zip(questions, rows)}  # same file order as load_wixqa

answers = json.load(open("runs/results/answers/wixqa_sample.json", encoding="utf-8"))
to_judge = [a for a in answers if not a["abstained"]]
prompts = [CORRECTNESS_PROMPT.format(question=by_id[a["id"]][0], reference=by_id[a["id"]][1], answer=a["answer"]) for a in to_judge]

input_tokens = int(sum(len(p) for p in prompts) / 4 * HAIKU_TOKENIZER_FACTOR)
worst = sonnet_cost(input_tokens, MAX_REPLY_TOKENS * len(prompts))
spent = spent_so_far()
print(f"{len(prompts)} answers to judge ({len(answers) - len(to_judge)} abstained). Sonnet estimate: ~{input_tokens:,} input tokens, up to ${worst:.3f} (already spent ${spent:.3f}, budget ${HAIKU_BUDGET:.2f})")
if spent + worst > HAIKU_BUDGET:
    raise SystemExit("Estimated spend would pass the budget. Stopping before any calls.")

judge = SonnetJudge()
records = []
try:
    for a in to_judge:
        question, reference = by_id[a["id"]]
        records.append({"id": a["id"], "type": a["type"], **judge_correctness(judge, question, reference, a["answer"])})
finally:
    record_spend(judge.cost)

summary = {
    "all": summarise_verdicts([r["verdict"] for r in records]),
    "expert": summarise_verdicts([r["verdict"] for r in records if r["type"] == "expert"]),
    "simulated": summarise_verdicts([r["verdict"] for r in records if r["type"] == "simulated"]),
    "abstained": len(answers) - len(to_judge),
    "usage": {"input_tokens": judge.input_tokens, "output_tokens": judge.output_tokens, "cost_usd": round(judge.cost, 4)},
}
with open("runs/results/answers/wixqa_correctness.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump({"summary": summary, "results": records}, f, indent=2, ensure_ascii=False)
    f.write("\n")
print(json.dumps(summary, indent=2))

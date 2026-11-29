# retrieval-scoreboard

Four retrieval methods compete to find the right IT help article. One scoreboard shows who wins, how fast, and at what cost.

> **TL;DR**
> - **What:** a reproducible benchmark of RAG search: vector, keyword (BM25), hybrid, and LLM reranking, scored with hit@k, MRR, Recall@5 and nDCG@10 on two synthetic exams and the public WixQA benchmark (6,221 real help-centre articles, 400 real questions).
> - **Winner:** reranking the shortlist with Claude Haiku, on every exam. On WixQA it lifts the right-answer-first rate from 31% to 57% (hit@5 up to 80%), for about $0.62–0.66 per 1,000 queries and ~1.5 s.
> - **Surprise:** hybrid search lost to vector search on the clean synthetic data but won on real data. The best method depends on the data, so measure on data like yours.
> - **Answers:** cited answers were 96–99% faithful to their sources, and all 10 unanswerable questions got "I don't know".
> - **Observability:** per-step tracing found a 2-second delay on every local model call (a Windows `localhost` quirk), fixed in one line.
> - Write-up: [docs/write-up.md](docs/write-up.md)

**Contents:** [What it is](#what-it-is) · [Dataset](#dataset) · [How to run](#how-to-run) · [Results](#results) · [Real-world round](#real-world-round-wixqa) · [Answers](#answers-with-citations-level-5) · [Roadmap](#roadmap)

## What it is

A small, reproducible benchmark for retrieval-augmented generation (RAG) search. The contestants:

| # | Method | In one line |
|---|--------|-------------|
| 1 | Vector search | Finds articles by meaning, using embeddings |
| 2 | Keyword search (BM25) | Finds articles by matching words |
| 3 | Hybrid | Blends vector and keyword results (Reciprocal Rank Fusion) |
| 4 | Vector + rerank | Vector search's top 10, re-ordered by an LLM that reads each article (local qwen2.5, or Claude Haiku) |

The arena: 200 synthetic IT help articles and two exams, v1 (30 questions) and v2 (60 fresh questions on randomly picked articles). Each question has one known right answer.

The scores: **hit@5** (right article in the top 5), **hit@1** (right article first), **MRR** (rewards ranking it higher), and the field's standard **Recall@5** and **nDCG@10**. For generated answers: **faithfulness** (is each claim supported by the cited articles?) and **abstention** (does it say "I don't know" when it should?).

## Why

Most RAG demos skip the question that matters in production: *is the search actually finding the right thing?* This project measures it. It compares methods on the same data with the same test, then adds observability (tracing, latency and cost) so the trade-offs are visible, not guessed.

The main library and exams are synthetic. The real-world round uses the public WixQA benchmark (Wix.com AI Research, MIT licence), which is downloaded locally and not stored in this repo. No other company or customer data is used.

## Dataset

### The library: 200 IT help articles

`data/articles.jsonl`, one article per line, 10 categories × 20 articles:

Passwords & sign-in · Multi-factor authentication · VPN & remote access · Email & calendar · Printers & scanning · Laptops & hardware · Wi-Fi & network · Software install & access · Chat & video meetings · Security & phishing

Every article follows the same help-desk structure (Symptoms → Cause → Steps → Still stuck?), runs about 120–220 words, and uses generic names ("the company VPN app", "your email app") rather than real products. Some articles are deliberate **near-twins** ("Battery Drains Too Quickly" vs "Battery Percentage Jumps or Stays Stuck"), so a method has to be precise, not just find "something about batteries".

```json
{"id": "KB0094", "title": "Low toner warning will not clear", "category": "Printers & scanning",
 "body": "Symptoms: The printer shows a low toner message even after you have replaced the cartridge... Cause: ... Steps: 1. ... Still stuck? ..."}
```

**How it was made.** Generated once with Claude Haiku (`claude-haiku-5-5`) by [`scripts/generate_articles.py`](scripts/generate_articles.py), using structured output and a quality gate (exact counts, word limits, no brand names, unique titles across the library). Two batches of 10 per category; the second batch saw the first batch's titles, to avoid repeats and create near-twins. The full recipe (prompts, model, settings, token usage and cost) is in [`data/articles.meta.json`](data/articles.meta.json). One duplicate title was found by the tests and repaired (KB0112); the repair is logged in the same file. Total cost: about US$0.056.

### The exam: 30 questions with a known answer

`data/questions.jsonl` is the golden set: each question names the one article that answers it.

| Type | Count | What it tests |
|------|------:|---------------|
| Easy | 8 | Wording close to the article title |
| Paraphrase | 12 | Same meaning, different words (where keyword search struggles) |
| Near-twin | 6 | Picking the right article over a lookalike |
| Messy | 4 | Real-user wording: vague, two problems in one, typos |

Three questions per category. The messy questions were written by hand from service desk experience; the rest were drafted with Claude and approved by a human reviewer. Questions describing two problems list the second article in `also_relevant`. The exam was written before any search method existed, so it can't be tuned to flatter one approach.

```json
{"id": "Q14", "question": "The battery says 60 percent and a minute later it says 15",
 "answer_article_id": "KB0112", "type": "near-twin"}
```

**Exam v2** (`data/questions_v2.jsonl`) adds 60 fresh questions: a fixed random seed picked 6 articles per category (none used in v1) and the type mix (6 easy, 18 paraphrase, 18 near-twin, 18 messy), so neither the writers nor any search result chose what it tests. The 18 messy questions were written by Mayank. It was committed before any method ran on it. Where an article has a genuine duplicate in another category, the duplicate is listed in `also_relevant`, and results are also reported with "lenient" marking that accepts it.

`data/unanswerable.jsonl` holds questions with **no** matching article. They aren't scored by hit@5. At Level 5, the right behaviour is to say "I don't know" rather than invent an answer.

### The score

[`src/scoreboard/scoring.py`](src/scoreboard/scoring.py) is the referee. Every method hands in a ranked list of article ids per question, and three scores are reported:

- **hit@5**: the share of questions whose right article is in the top 5
- **hit@1**: the share where it's the very first result
- **MRR** (mean reciprocal rank): 1 ÷ the right article's rank (1, ½, ⅓, …; 0 if missing), averaged. Rewards ranking it higher

A random-guess baseline ([`scripts/random_baseline.py`](scripts/random_baseline.py)) sets the floor: 5 picks from 200 articles is about 2.5% expected.

With only 30 questions, each question is worth 3.3 points, so small gaps between methods can be luck. Results are read alongside the per-type breakdown.

## How to run

Needs [uv](https://docs.astral.sh/uv/). uv installs the pinned Python 3.11 and dependencies for you.

```powershell
uv sync                      # install pinned dependencies
copy .env.example .env       # then add your keys (only needed to regenerate the articles)
uv run python -m scoreboard  # run the scoreboard
uv run pytest                # run the tests
uv run python scripts/random_baseline.py   # score the random baseline
```

### Vector search (Level 2)

Runs locally and free with [Ollama](https://ollama.com):

1. Install Ollama and start the app.
2. Pull the embedding model (about 274 MB): `ollama pull nomic-embed-text`
3. Run:

```powershell
uv run python scripts/embed_articles.py       # embed the 200 articles (cached in runs/embeddings/)
uv run python scripts/run_vector_search.py    # score the exam: hit@5, hit@1, MRR, by question type
```

Results above used `nomic-embed-text` with digest `0a109f422b47`. Articles are embedded as title + body with the `search_document: ` prefix, questions with `search_query: `.

### Keyword search (Level 3)

No Ollama or API key needed:

```powershell
uv run python scripts/run_bm25_search.py      # BM25 on the exam: hit@5, hit@1, MRR, by question type (add --exam v2 for exam v2)
uv run python scripts/compare_methods.py runs/results/vector_nomic-embed-text_0a109f422b47_v1.json runs/results/bm25_v1.json
```

BM25 uses the standard [rank-bm25](https://pypi.org/project/rank-bm25/) implementation (`BM25Okapi`, default settings) over title + body, with our own tokenizer: lowercase, punctuation splits words, common stop words dropped.

### Hybrid and rerank (Level 4)

Ollama running with both models pulled (`ollama pull nomic-embed-text`, `ollama pull qwen2.5:7b`):

```powershell
uv run python scripts/run_hybrid_search.py                    # hybrid, equal weights (add --exam v2)
uv run python scripts/run_hybrid_search.py --weights 0.7,0.3  # hybrid, vector 70% / BM25 30%
uv run python scripts/run_rerank.py                           # vector top 10 + qwen2.5 rerank (add --exam v2)
```

Hybrid merges each method's top 20 with Reciprocal Rank Fusion (k = 60). The reranker is qwen2.5:7b (Q4_K_M, digest `845dbda0ea48`, temperature 0), given the question and the 10 candidates and asked to list them in order; if its reply can't be read, vector search's order is kept (it happened 0 times in 90).

### Regenerating the data

The article library is already committed. To regenerate it (needs `ANTHROPIC_API_KEY` in `.env`; costs a few cents):

```powershell
uv run --env-file .env python scripts/generate_articles.py
```

## Results

_Two exams: v1 (30 questions) and v2 (60 fresh questions on randomly picked articles, frozen before any method ran). Strict marking: only the listed article counts. Every method was run once per exam with settings fixed in advance. Latency and cost per query: [docs/latency-cost.md](docs/latency-cost.md)._

| Method | v1 hit@5 | v1 hit@1 | v1 MRR | v2 hit@5 | v2 hit@1 | v2 MRR | Cost |
|--------|------:|------:|----:|------:|------:|----:|-----:|
| **Vector + rerank (Claude Haiku)** | **100.0%** | **93.3%** | **0.967** | **100.0%** | **91.7%** | **0.956** | US$0.04 for both exams, ~1.2s per question |
| Vector + rerank (qwen2.5:7b, local) | 96.7% | 86.7% | 0.917 | 98.3% | 90.0% | 0.938 | $0, ~2s per question |
| Vector (nomic-embed-text, local) | 100.0% | 80.0% | 0.874 | 98.3% | 83.3% | 0.892 | $0 |
| Hybrid, weighted 70% vector / 30% BM25 | 93.3% | 70.0% | 0.786 | 91.7% | 78.3% | 0.847 | $0 |
| Hybrid, equal weights | 93.3% | 70.0% | 0.776 | 91.7% | 76.7% | 0.835 | $0 |
| Keyword (BM25) | 73.3% | 50.0% | 0.590 | 85.0% | 63.3% | 0.723 | $0 |
| Random (floor baseline, seed 42) | 0.0% | 0.0% | 0.000 | – | – | – | – |

**Level 4 in one line: reranking helped, hybrid hurt.**

- **Reranking** (a local LLM reads vector search's top 10 and re-orders them) is the only method to beat vector search alone: v2 hit@1 83.3% → 90.0%, with the biggest gains on paraphrase and messy questions. The cost: about 2 seconds per question (4 before the Level 6 fix), and one v1 near-twin question pushed out of the top 5. [docs/rerank-results.md](docs/rerank-results.md)
- **Hybrid** (vector + BM25 merged with RRF) scored *below* vector search alone, even with vector weighted at 70% (a weighting chosen before running). When BM25 fails on real-user wording, its wrong guesses still get votes. "Hybrid always wins" didn't hold on this data. [docs/hybrid-results.md](docs/hybrid-results.md)
- Exam v2 details and lenient marking: [docs/exam-v2-results.md](docs/exam-v2-results.md). The v1 results by type follow.

**By question type, exam v1 (MRR)**

| Type | n | Vector | BM25 |
|------|--:|-------:|-----:|
| Easy | 8 | 1.000 | 1.000 |
| Paraphrase | 12 | 0.903 | 0.496 |
| Near-twin | 6 | 0.783 | 0.542 |
| Messy | 4 | 0.675 | 0.125 |

**Reading it.**

- When questions use the article's own words, the two methods tie: both put all 8 easy questions first.
- The further the wording drifts, the bigger vector search's lead. On messy, real-user questions BM25 missed the top 5 for 3 of 4.
- Question by question, vector search ranked the right article higher 13 times, BM25 once, and they tied 16 times; no question beat both. Full head-to-head: [docs/head-to-head-v1.md](docs/head-to-head-v1.md).
- Vector search is at the hit@5 ceiling on v1, so hit@1 and MRR carry the comparison. The exam was not edited after seeing results.
- **Exam v2 confirmed it on fresh, randomly chosen ground:** vector search leads again (MRR 0.892 vs 0.723), with the widest gap again on real-user, messy wording (0.801 vs 0.456). Next test: a library about 30 times larger, from real data (#30).

### Real-world round: WixQA

400 human questions (200 real support tickets, 200 distilled support chats) over 6,221 real help-centre articles. Any of a question's 1–3 correct articles counts.

| Method | hit@5 | hit@1 | MRR |
|---|--:|--:|--:|
| **Hybrid 70/30 + rerank (Claude Haiku)** | **80.2%** | 56.0% | **0.661** |
| Vector + rerank (Claude Haiku) | 76.8% | **57.0%** | 0.653 |
| Vector + rerank (qwen2.5:7b, local) | 72.2% | 45.2% | 0.559 |
| Hybrid, 70% vector / 30% BM25 | 70.0% | 34.5% | 0.481 |
| Hybrid, equal weights | 68.0% | 35.0% | 0.472 |
| Vector (nomic-embed-text, local) | 66.8% | 31.2% | 0.441 |
| BM25 | 52.0% | 23.5% | 0.340 |

- **Reranking wins on real data too, by the biggest margin yet:** Haiku reranking lifts hit@1 from 31% to 57%, for US$0.25 across all 400 questions (1.5 seconds each). The free local qwen reranker is second. Reranking the hybrid 70/30 shortlist instead finds more right articles (hit@5 80.2%, nDCG@10 0.664) but barely changes which comes first, so the reranker is the bigger lever.
- **Without reranking, the ranking flipped:** on real data, combining vector search with BM25 helped, most of all on chat-style questions.
- **Real data is much harder:** MRR about half of the synthetic exams'.
- The WixQA paper reports a different, LLM-judged metric (context recall), so its numbers aren't directly comparable, but the pattern matches: embeddings beat BM25, and support tickets score higher than distilled chats. Details, the split by question set and the paper comparison: [docs/wixqa-results.md](docs/wixqa-results.md).

To reproduce: download `wix_kb_corpus/wix_kb_corpus.jsonl`, `wixqa_expertwritten/test.jsonl` (save as `expertwritten.jsonl`) and `wixqa_simulated/test.jsonl` (as `simulated.jsonl`) from https://huggingface.co/datasets/Wix/WixQA into `runs/wixqa/`, then run `uv run --env-file .env python scripts/run_wixqa.py` (this also runs the rerankers; the Claude Haiku one uses the API and prints a cost estimate first, capped at US$1). Embedding the 6,221 articles takes about 11 minutes once; it's cached after that.

WixQA: Wix.com AI Research, MIT Licence. Cohen et al., 2025, [arXiv:2505.08643](https://arxiv.org/abs/2505.08643).

### Standard metrics: Recall@5 and nDCG@10

The field's usual retrieval metrics (nDCG@10 is the headline of the BEIR and MTEB benchmarks), counting every correct article for a question:

| Method | v1 nDCG@10 | v2 nDCG@10 | WixQA nDCG@10 | WixQA Recall@5 |
|---|--:|--:|--:|--:|
| Hybrid 70/30 + rerank (Claude Haiku) | – | – | **0.664** | **0.747** |
| Vector + rerank (Claude Haiku) | **0.990** | **0.990** | 0.647 | 0.715 |
| Vector + rerank (qwen2.5:7b) | 0.934 | 0.967 | 0.583 | 0.669 |
| Vector | 0.914 | 0.947 | 0.507 | 0.610 |
| Hybrid, 70/30 | 0.850 | 0.912 | 0.545 | 0.647 |
| Hybrid, equal | 0.842 | 0.886 | 0.541 | 0.628 |
| BM25 | 0.677 | 0.770 | 0.395 | 0.474 |

Same story as hit@5 and MRR: reranking leads everywhere (Haiku first, local qwen second); without reranking, vector search leads on the synthetic exams and the 70/30 hybrid on real data. Full table and definitions: [docs/standard-metrics.md](docs/standard-metrics.md). To recompute from saved rankings: `uv run python scripts/rescore_results.py`.

### Answers with citations (Level 5)

Claude Haiku answers from the top 5 retrieved articles, cites them, and must say "I don't know" when they don't cover the question. A second Haiku call judges whether each claim is supported by the cited articles.

| Set | Faithfulness | Fully supported | Cited a correct article | Said "I don't know" |
|---|--:|--:|--:|--:|
| Exam v2 (60) | 0.987 | 88.3% | 100% | 0% |
| WixQA sample (100) | 0.960 | 73.1% | 64.5% | 7% |
| **Unanswerable (10)** | – | – | – | **100%** |

Every unanswerable question got "I don't know", and no answer cited an article outside its shortlist. US$0.16 for 200 questions. The WixQA row is a seeded sample of 100 of the 400 questions. A small human spot-check (3 answers) agreed with the judge. Details and caveats (Haiku judging Haiku; small spot-check): [docs/answer-results.md](docs/answer-results.md). Run: `uv run --env-file .env python scripts/run_answers.py`.

**Bonus: answer correctness on WixQA.** Faithful isn't the same as correct. Claude Sonnet compared the 93 WixQA answers with WixQA's expert-written answers: 41% correct, 43% partly (missing steps or details), 16% wrong (ExpertWritten 3% wrong, Simulated 23%). 12 of the 15 wrong answers didn't cite a correct article. In a blind 10-answer human spot-check, the judge and the human agreed exactly on 3 and were within one grade on all 10, and the judge was the stricter in 6 of the 7 disagreements, so read 41% as the strict reading (correct plus partly: 84%). US$0.20. Details: [docs/answer-results.md](docs/answer-results.md#bonus-answer-correctness-on-wixqa). Run: `uv run --env-file .env python scripts/run_correctness.py`.

## Roadmap

- [x] **Level 1: Build the library.** 200 synthetic articles, a 30-question test set, the hit@5 scorer and a random baseline
- [x] **Level 2: Meaning search.** Vector search with local embeddings (nomic-embed-text via Ollama), cosine similarity, hit@1 and MRR
- [x] **Level 3: Keyword search.** BM25 with our own tokenizer, a question-by-question head-to-head, and a harder exam v2 to re-test both methods
- [x] **Level 4: Boss fight.** Hybrid search (equal and weighted RRF) and reranking with a local LLM
- [x] **Level 5: Answer and cite.** Cited answers with Claude Haiku, a citation check, a claim-level faithfulness judge, and an abstention test
- [x] **Level 6: X-ray vision.** Tracing, p50/p95 latency per step and cost per 1,000 queries; the trace found a 2-second delay on every local call. [docs/latency-cost.md](docs/latency-cost.md)
- [x] **Level 7: Ship it.** TL;DR, a one-page write-up and the v1.0.0 release

**Future work:** merge the cross-category duplicate articles; calibrate the correctness judge against human grades and test its strictness against more human graders; a numpy index for faster vector search at scale.

## Licence

[MIT](LICENSE)

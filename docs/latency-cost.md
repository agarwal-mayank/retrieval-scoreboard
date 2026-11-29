# Level 6: latency and cost per query

Every local step was timed once per question with a small tracer (`src/scoreboard/tracing.py`), which writes one span per step to `runs/traces/`. p50 is the typical time, and p95 the slow end (only 5% of questions are slower); the percentile function was written by Mayank, test-first. Claude Haiku steps weren't re-run (that would cost money): their time and cost come from the logged runs. Measured on Mayank's PC (local GPU for Ollama).

`scripts/measure_latency.py` reproduces the local timings ($0).

## The trace found a bug: a 2-second delay on every local call

The first trace showed question embedding taking **2.1 seconds** every time, with almost no spread (p95 2.19 s), while embedding 200 articles in batches had taken 22 seconds in total. A constant delay like that points at the connection, not the model. On Windows, the address `localhost` is tried over IPv6 first, and the fallback costs about 2 seconds per request. Switching the Ollama address to `127.0.0.1`:

| Step | Before (localhost) | After (127.0.0.1) |
|---|--:|--:|
| Embed one question, p50 | 2,147 ms | 80 ms |
| qwen rerank, per question (v2) | 4.3 s | 2.0 s |

That is the point of observability: a 25× slowdown that no accuracy metric would ever show.

## Per-step latency (after the fix)

| Step | v2, 200 articles: p50 / p95 | WixQA, 6,221 articles: p50 / p95 |
|---|--:|--:|
| Embed the question (Ollama) | 80 / 110 ms | 106 / 118 ms |
| Vector search, top 20 | 22 / 30 ms | 742 / 809 ms |
| BM25, top 20 | 0.7 / 1.3 ms | 23 / 54 ms |
| RRF fusion | 0.04 / 0.05 ms | 0.05 / 0.07 ms |

Vector search on WixQA (742 ms) is the slowest local step: it compares the question with all 6,221 vectors one by one in plain Python. A numerical library (numpy) or a vector database would make this a few milliseconds; at 200 articles it doesn't matter.

## Per-query latency and cost, by method

| Method | Typical latency, v2 | Typical latency, WixQA | Cost per 1,000 queries |
|---|--:|--:|--:|
| BM25 | ~1 ms | ~23 ms | $0 |
| Vector | ~0.1 s | ~0.85 s | $0 |
| Hybrid 70/30 | ~0.1 s | ~0.87 s | $0 |
| Vector + qwen rerank (local) | ~2.1 s | ~5.6 s* | $0 |
| Vector + Haiku rerank | ~1.4 s | ~2.3 s | $0.41 (v2) / $0.62 (WixQA) |
| Hybrid 70/30 + Haiku rerank | – | ~2.4 s | $0.66 |
| + cited answer and faithfulness judge (Haiku) | not timed | not timed | $0.81 |

Typical latency = the p50 retrieval steps plus the reranker's average seconds per question. *qwen on WixQA was measured only before the fix (4.8 s, including the ~2 s delay); not re-run.

## Findings

- **The trace paid for itself:** it found a 2-second delay on every local model call, fixed with a one-line change.
- **Reranking is the cost of accuracy.** Retrieval alone is well under a second; the reranker adds 1.3–2 seconds per question. Haiku is faster than local qwen here (about 1.4 s vs 2.0 s on v2) and the more accurate of the two, at about $0.41–0.66 per 1,000 queries.
- **A full answer (retrieve, rerank, answer, judge) costs about $1.50 per 1,000 queries with Haiku**, $0.66 for reranking plus $0.81 for answering and judging. In production the judge would usually run on a sample, not every query.
- **At scale, vector search needs a real index.** The plain-Python scan grows with the library (22 ms → 742 ms from 200 to 6,221 articles).

## Caveats

- One machine, one run; Haiku times include network time to the API and were logged as averages, not percentiles.
- qwen's reranking isn't perfectly repeatable across sessions, even at temperature 0: the timing re-run on v2 scored MRR 0.921 (hit@1 86.7%), against 0.938 (90.0%) in the earlier runs. The scoreboard keeps the earlier figure and notes the spread.

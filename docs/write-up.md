# Retrieval scoreboard: what actually finds the right help article?

*A one-page write-up. Every number links back to a detailed results page in this repo.*

## The problem

Retrieval-augmented generation (RAG) answers questions from a library of documents, so it's only as good as its search. If search hands the model the wrong article, the answer is wrong or made up. Most RAG demos never measure that step. This project does: it compares search methods on the same documents with the same exams, then checks the generated answers and what each method costs in time and money.

## Method

- **Libraries:** 200 synthetic IT help articles (10 categories, with deliberate lookalike pairs), and the public WixQA benchmark: 6,221 real help-centre articles from Wix.com AI Research (MIT licence; Cohen et al., 2025, [arXiv:2505.08643](https://arxiv.org/abs/2505.08643)).
- **Exams:** v1 (30 questions) and v2 (60 questions on articles picked by a seeded random script, committed before any method ran), mixing easy, paraphrased, lookalike and messy real-user wording; WixQA's 400 human questions (200 support tickets, 200 distilled support chats); and 10 questions with no answer in the library.
- **Methods:** keyword search (BM25), vector search (nomic-embed-text, local), hybrid (Reciprocal Rank Fusion, equal and 70/30 weights), and reranking the top 10 with an LLM (local qwen2.5:7b or Claude Haiku).
- **Scores:** hit@5, hit@1, MRR, Recall@5 and nDCG@10 for search; for answers, citation checks, claim-level faithfulness judged by Claude Haiku, and abstention. Latency per step (p50/p95) and cost per 1,000 queries.

## Findings

1. **Reranking is the biggest lever.** On every exam, an LLM re-reading the top 10 had the best MRR of any method. On WixQA, Claude Haiku lifted hit@1 from 31.2% to 57.0% and MRR from 0.441 to 0.653 ([WixQA results](wixqa-results.md)). Reranking a better shortlist (hybrid 70/30) found more right articles (hit@5 80.2%, nDCG@10 0.664) but didn't change which came first.
2. **The best search method depends on the data.** On the clean synthetic library, hybrid scored *below* vector search alone (v2 MRR 0.847 vs 0.892) ([hybrid results](hybrid-results.md)); on real WixQA data, hybrid beat it (0.481 vs 0.441). "Hybrid always wins" isn't a law.
3. **Real-user wording is the hardest test.** The messy, real-user questions were the hardest for every method (v2 messy MRR: vector 0.801, BM25 0.456) ([exam v2 results](exam-v2-results.md)), and WixQA's chat-based questions scored below its support tickets.
4. **Grounded answers, and honest refusals.** Generated answers were 0.960–0.993 faithful to their cited articles, no answer cited an article it wasn't given, and all 10 unanswerable questions got "I don't know" ([answer results](answer-results.md)).
5. **Measuring time finds what accuracy can't.** Per-step tracing showed a constant 2-second delay on every local model call, caused by Windows resolving `localhost` over IPv6 first; one line (127.0.0.1) made question embedding 25× faster ([latency and cost](latency-cost.md)). Retrieval runs locally in under a second for $0; reranking adds 1.3–2 seconds, and Haiku costs $0.41–0.66 per 1,000 queries.

## Caveats

- Small exams (30 and 60 questions; each v2 question is worth about 1.7 points of hit@5), and one run per method.
- The faithfulness judge is the same model family as the answer writer; a 3-answer human spot-check agreed with it, but that's a small sample.
- Answer correctness against WixQA's expert answers (bonus): 41% correct, 43% partly, 16% wrong, judged by Claude Sonnet. A blind 10-answer human spot-check found the judge stricter than a human (3 of 10 exact, all within one grade, judge stricter in 6 of 7), so 41% is the strict reading; correct plus partly is 84%. The WixQA answer results use a seeded sample of 100 of the 400 questions.
- Local models aren't perfectly repeatable: a qwen re-run scored MRR 0.921 vs 0.938.

## What I'd do in production

- Evaluate on the organisation's own documents and real questions, with a golden set built and frozen before tuning anything.
- Start with vector search plus an LLM reranker; add hybrid only if it measurably helps on that data.
- Use a proper vector index (the plain-Python scan took 742 ms at 6,221 articles), and track p95 latency and cost per 1,000 queries from day one.
- Keep the "I don't know" rule and citation checks on every answer; run the faithfulness judge on a sample, with regular human review.

## What I learned

The most surprising thing for me was the 2-second localhost bug. I did not know something like this existed, and 2 seconds per query is a huge chunk of time. On the synthetic data set, hybrid losing was also a little surprising, as I had always heard that hybrid is usually the best strategy. Writing my own code helped me understand the nitty-gritty in a way that would not have been possible if I had let Claude do all the work. Now I understand how each component works and how they fit together. If you're starting out with your first eval, take it slow. Use one strategy at a time and slowly build on top of the previous ones. In a production environment, use a combination of strategies. No single method is the winner; it all depends on your use case.

## Why it matters for platform teams

It is paramount for platform and enterprise teams to measure everything before putting it into production, because blindly using AI will not give you insights. AI implementation needs to be supported by hard data. Evals give you the accuracy of the results, and observability lets you diagnose any leaks in your pipeline. The bare minimum you should know before a RAG implementation is the average accuracy of the returned results, which strategy works best for your particular data set and queries, and which model works best. You may not need Opus when Haiku can do your bidding. When I did the citations exercise, I realised the value of answering "I don't know" instead of giving a bad answer or an unsupported claim. And I wouldn't ship on accuracy alone: set three gates up front (quality, p95 latency and cost per 1,000 queries), and go live only when all three pass.

---

*Built by Mayank Agarwal with Claude Code. Code, data recipes and every result: this repository.*

# Level 5: answers with citations, faithfulness and abstention

Claude Haiku (`claude-haiku-5-5`, effort low) answers each question from the top 5 retrieved articles, citing them as [1]–[5], and must reply exactly "I don't know" if they don't contain the answer. The citations are checked by code (`check_citations`, written by Mayank). A second Haiku call, the judge, splits each answer into claims and marks each one supported or unsupported by the articles the answer cited.

Retrieval reuses the best saved rankings: vector search + Haiku rerank for v1 and v2, and hybrid 70/30 + Haiku rerank for a seeded sample of 100 WixQA questions. The 10 unanswerable questions (5 written by Mayank) get vector search's top 5. Each set was run once.

## Results

| Set | Questions | Said "I don't know" | Cited anything | All citations valid | Cited a correct article | Faithfulness | Fully supported answers |
|---|--:|--:|--:|--:|--:|--:|--:|
| Exam v1 | 30 | 0% | 100% | 100% | 100% | 0.993 | 93.3% |
| Exam v2 | 60 | 0% | 100% | 100% | 100% | 0.987 | 88.3% |
| WixQA sample | 100 | 7% | 100% | 100% | 64.5% | 0.960 | 73.1% |
| **Unanswerable** | 10 | **100%** | – | – | – | – | – |

"Cited a correct article", faithfulness and fully supported are over the questions the model answered. Faithfulness = supported claims ÷ all claims, averaged over answers.

## Findings

- **No answer beats a bad answer, and it held.** All 10 unanswerable questions got "I don't know", including the borderline meeting-room projector question (U06), where a related monitor article was in the shortlist.
- **On the synthetic exams, answers are almost entirely grounded:** faithfulness 0.99, every answer cited a correct article, and no made-up citations.
- **On real data, it's harder:** faithfulness 0.96, and 73% of answers are fully supported. About a quarter contain at least one claim the judge couldn't find in the cited articles. The model cited a correct article 64.5% of the time, close to the retrieval hit@1 for this setup (56%) plus the questions where a correct article was further down the top 5.
- **7% of real questions got "I don't know".** These are likely cases where retrieval didn't bring the right article into the top 5 (top-5 hit rate for this setup: 80%), so refusing is the safe outcome.
- **No made-up citations anywhere:** every citation pointed at an article actually in the shortlist.

## Caveats

- **Haiku judging Haiku** may be lenient. Human spot-check: Mayank reviewed 3 WixQA answers (DNS records after a migration, resending an email campaign, unpublishing a site) and found all three reasonable, matching the judge (fully supported, fully supported, and mostly supported with 1 of 8 claims flagged). The human and the judge agreed on 3 of 3, but this is a plausibility check by someone who isn't a Wix expert, not ground truth, and n = 3 is a small sample.
- The judge's claim-by-claim replies weren't saved, only the counts, so the flagged claim in the unpublishing answer can't be identified afterwards (its cited articles mention every step it describes). Saving the judge's full reply is a fix for the next run.
- "Cited a correct article" uses the dataset's answer key. A cited article that isn't in the key can still be a valid source (e.g. a duplicate article), so this is a strict measure.
- One run per set; the WixQA sample is 100 of the 400 questions (seed 2026).

## Cost

US$0.1617 for all 200 questions (706k input and 182k output tokens), answers and judging together. Total actual Haiku spend for the project: about US$0.71.

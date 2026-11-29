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

## Bonus: answer correctness on WixQA

Faithfulness checks an answer against the articles it cited. Correctness checks it against the right answer. Claude Sonnet (`claude-sonnet-5-5`, thinking off, effort low), a larger model than the Haiku writer, compared each saved WixQA answer with WixQA's expert-written reference answer. It graded each one CORRECT (same solution, nothing that matters left out), PARTLY (on the right track but missing steps or details, or one wrong detail) or WRONG, with a one-sentence reason. It saw only the question, the reference and the answer, not the articles. The 7 "I don't know" answers weren't judged. Every judge reply is saved in `runs/results/answers/wixqa_correctness.json`.

| Set | Judged | Correct | Partly | Wrong |
|---|--:|--:|--:|--:|
| WixQA sample | 93 | 40.9% | 43.0% | 16.1% |
| ExpertWritten | 33 | 51.5% | 45.5% | 3.0% |
| Simulated | 60 | 35.0% | 41.7% | 23.3% |

All 93 judge replies were readable. Cost: US$0.196 (56,221 input and 8,359 output tokens).

### Findings

- **Faithful isn't the same as correct.** 96% faithfulness (above) becomes 41% fully correct against the expert answer. 10 answers that were fully supported by their cited articles were still judged wrong: they stuck to the wrong article.
- **Wrong answers mostly start with retrieval.** 12 of the 15 wrong answers didn't cite a correct article.
- **Chat-style questions are hardest again.** Simulated: 23% wrong, against 3% for ExpertWritten.

### Human spot-check (10 answers, blind)

Mayank graded 10 answers picked at random with seed 2026 (3 judged correct, 4 partly, 3 wrong, shuffled) without seeing the judge's grades:

| Answer | Judge | Mayank |
|---|---|---|
| E040 booking form | Partly | Wrong |
| S020 edit my website | Correct | Correct |
| S094 add static pages | Correct | Correct |
| E187 new domain and site | Correct | Correct |
| E026 buy a new plan | Partly | Correct |
| S151 change Premium plan | Partly | Correct |
| S057 booking hours live | Partly | Correct |
| S172 free shipping for a sample | Wrong | Partly |
| S035 connect a GoDaddy domain | Wrong | Partly |
| S076 missing DNS records | Wrong | Partly |

- **Exact agreement: 3 of 10.** Within one grade: 10 of 10. No answer was called correct by one and wrong by the other.
- **The judge was stricter than the human** in 6 of the 7 disagreements. Its reasons show why: it marks down any step in the reference that's missing, such as the account email locator (E026) or reassigning the domain back (S151). The human graded on whether the user would get helped. E040 is the one case where the human was stricter.
- **Read 41% as the strict reading.** Correct plus partly is 84%. The human sample isn't ground truth (a non-expert, 10 answers), but it points the same way: the worry going in was a lenient judge, and here the bigger risk was a judge that marks against the reference too literally.
- **S076 (missing DNS records) is faithful but wrong.** All 9 of its claims were supported by its cited articles, it cited a correct article, and it passed the earlier 3-answer faithfulness spot-check. But it explains how to add records in Wix, and misses the expert's key point: Wix doesn't keep old DNS records, so ask the previous host. The judge said wrong and Mayank said partly; neither called it correct.
- **Mayank's view (an opinion, not a measured finding):** on purely technical support questions, an LLM judge tends to grade harsher than a human reader. Our 10-answer sample is consistent with that (the judge was stricter in 6 of 7 disagreements), but it is too small to prove it, and on S076 the judge's stricter grade was arguably the right one.

### Caveats

- 10 spot-checked answers, graded by someone who isn't a Wix expert. Reference answers vary a lot in length, and a long reference has more steps to miss.
- Sonnet is a different size, not a different model family, from the Haiku writer.
- One run, on the same seeded 100 of the 400 WixQA questions.
- Next step before trusting the numbers: calibrate the judge, for example by adding a few human-graded examples to its prompt, then check agreement on a fresh sample. Also test judge strictness against more human graders.

Run: `uv run --env-file .env python scripts/run_correctness.py`. Total actual model spend for the project: about US$0.91.

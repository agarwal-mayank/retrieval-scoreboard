"""Level 5: answer from retrieved articles with citations, then judge faithfulness.

Claude Haiku writes the answer from the top 5 articles, citing them as [1]-[5],
and replies "I don't know" when they don't cover the question. A second Haiku
call (the judge) lists the answer's claims and marks each one supported or not
by the articles the answer cited.
"""

import re

from scoreboard.citations import ABSTAIN, check_citations, extract_citations, is_abstention
from scoreboard.rerank import haiku_cost, trim_words

MAX_WORDS = 400  # per article in a prompt

ANSWER_PROMPT = """You are an IT help desk assistant. Answer the user's question using ONLY the numbered articles below.

Rules:
- Cite the article behind every sentence with its number in square brackets, e.g. [2].
- If the articles don't contain the answer, reply with exactly: I don't know
- No more than 120 words.

Question: {question}

Articles:
{articles}"""

JUDGE_PROMPT = """You check whether an answer is supported by its source articles.

Split the answer into its separate factual claims. For each claim, decide whether the source articles below state or directly imply it.

Reply with one line per claim, in exactly this form and nothing else:
SUPPORTED: <claim>
UNSUPPORTED: <claim>

Answer:
{answer}

Source articles:
{articles}"""


def numbered(articles):
    return "\n\n".join(f"[{i}] {a['title']}\n{trim_words(a['body'], MAX_WORDS)}" for i, a in enumerate(articles, start=1))


def parse_judgement(reply):
    """(supported, unsupported) claim counts from the judge's reply."""
    supported = len(re.findall(r"^\s*SUPPORTED\s*:", reply, flags=re.M | re.I))
    unsupported = len(re.findall(r"^\s*UNSUPPORTED\s*:", reply, flags=re.M | re.I))
    return supported, unsupported


class HaikuWriter:
    """Calls Claude Haiku and keeps token totals (needs ANTHROPIC_API_KEY)."""

    def __init__(self, client=None, model="claude-haiku-5-5"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0

    def ask(self, prompt, max_tokens=2000):
        # No temperature/top_p/top_k: this model rejects them.
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        return "".join(b.text for b in response.content if b.type == "text").strip()

    @property
    def cost(self):
        return haiku_cost(self.input_tokens, self.output_tokens)


def answer_and_judge(writer, question, shortlist_articles, relevant):
    """Answer one question from its shortlist, check citations, and judge faithfulness."""
    shortlist_ids = [a["id"] for a in shortlist_articles]
    answer = writer.ask(ANSWER_PROMPT.format(question=question, articles=numbered(shortlist_articles)))
    record = {"answer": answer, "abstained": is_abstention(answer)}
    cited = extract_citations(answer, shortlist_ids)
    record["cited"] = cited
    record.update(check_citations(cited, shortlist_ids, relevant))
    if record["abstained"]:
        return record
    sources = [a for a in shortlist_articles if a["id"] in cited]
    if not sources:
        record.update(supported=0, unsupported=None)  # nothing cited, nothing to check against
        return record
    judgement = writer.ask(JUDGE_PROMPT.format(answer=answer, articles=numbered(sources)))
    supported, unsupported = parse_judgement(judgement)
    record.update(supported=supported, unsupported=unsupported, judgement=judgement)  # keep the claim-by-claim reply
    return record


def summarise(records, answerable=True):
    """Level 5 metrics over a list of answer records."""
    n = len(records)
    answered = [r for r in records if not r["abstained"]]
    judged = [r for r in answered if r.get("unsupported") is not None and (r["supported"] + r["unsupported"]) > 0]
    out = {"questions": n, "abstained": sum(r["abstained"] for r in records) / n}
    if answered:
        out["cited_any"] = sum(r["cited_any"] for r in answered) / len(answered)
        out["all_valid"] = sum(r["all_valid"] for r in answered) / len(answered)
        if answerable:
            out["cites_correct"] = sum(r["cites_correct"] for r in answered) / len(answered)
    if judged:
        out["faithfulness"] = sum(r["supported"] / (r["supported"] + r["unsupported"]) for r in judged) / len(judged)
        out["fully_supported"] = sum(r["unsupported"] == 0 for r in judged) / len(judged)
    return out


__all__ = ["ABSTAIN", "answer_and_judge", "summarise", "parse_judgement", "HaikuWriter", "numbered"]

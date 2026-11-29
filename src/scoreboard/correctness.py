"""Bonus: answer correctness on WixQA.

Faithfulness (Level 5) checks an answer against the articles it cited. This
checks it against the right answer: WixQA's expert-written reference. Claude
Sonnet, a larger model than the Haiku writer, grades each answer correct,
partly (right but missing steps or details) or wrong, with a one-line reason.
"""

import re

SONNET_INPUT_PER_M = 2.00  # US$, checked 2026-11-29 on platform.claude.com/docs/en/about-claude/pricing
SONNET_OUTPUT_PER_M = 10.00
MAX_REPLY_TOKENS = 150

VERDICTS = ("correct", "partly", "wrong")

CORRECTNESS_PROMPT = """You grade a help-desk answer against an expert's reference answer.

Compare the candidate answer with the reference answer for this question:
- CORRECT: it gives the same solution as the reference, with no step or fact that matters left out.
- PARTLY: it is on the right track but misses steps or details the user needs, or adds a wrong detail to an otherwise right answer.
- WRONG: it gives a different or wrong solution, or does not answer the question.
Wording, length and extra correct detail don't matter.

Reply with exactly two lines and nothing else:
VERDICT: CORRECT or PARTLY or WRONG
REASON: <one sentence>

Question: {question}

Reference answer:
{reference}

Candidate answer:
{answer}"""


def parse_verdict(reply):
    """"correct", "partly" or "wrong" from the judge's reply; None if it can't be read."""
    match = re.search(r"^\s*VERDICT\s*:\s*(CORRECT|PARTLY|WRONG)\b", reply, flags=re.M | re.I)
    return match.group(1).lower() if match else None


def summarise_verdicts(verdicts):
    """Boss fight #9 (Mayank): turn a list of verdicts into the correctness scores.

    verdicts is a list like ["correct", "partly", None, "wrong"], where None
    means the judge's reply couldn't be read.

    Returns {"judged": ..., "correct": ..., "partly": ..., "wrong": ..., "unreadable": ...}:
      judged:      how many verdicts were readable
      correct, partly, wrong: each one's share of the readable verdicts (0.0-1.0)
      unreadable:  how many were None
    With no readable verdicts, the three shares are 0.0.
    """

    readable = [v for v in verdicts if v is not None]
    judged = len(readable)
    unreadable = len(verdicts) - judged
    if judged == 0:
        return {"judged": 0, "correct": 0.0, "partly": 0.0,
                "wrong": 0.0, "unreadable": unreadable}
    return {
        "judged": judged,
        "correct": readable.count("correct") / judged,
        "partly": readable.count("partly") / judged,
        "wrong": readable.count("wrong") / judged,
        "unreadable": unreadable,
    }

def sonnet_cost(input_tokens, output_tokens):
    return input_tokens / 1e6 * SONNET_INPUT_PER_M + output_tokens / 1e6 * SONNET_OUTPUT_PER_M


class SonnetJudge:
    """Calls Claude Sonnet with thinking off and keeps token totals (needs ANTHROPIC_API_KEY)."""

    def __init__(self, client=None, model="claude-sonnet-5-5"):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0

    def ask(self, prompt):
        # "between_tools" is how this model turns thinking off; we pay only for the two-line reply.
        response = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_REPLY_TOKENS,
            thinking={"type": "between_tools"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        return "".join(b.text for b in response.content if b.type == "text").strip()

    @property
    def cost(self):
        return sonnet_cost(self.input_tokens, self.output_tokens)


def judge_correctness(judge, question, reference, answer):
    """{"verdict", "reply"} for one answer; the full reply is kept for spot-checks."""
    reply = judge.ask(CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer))
    return {"verdict": parse_verdict(reply), "reply": reply}

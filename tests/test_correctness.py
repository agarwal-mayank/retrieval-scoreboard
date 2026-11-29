"""Tests for the WixQA answer-correctness judge, using a fake model (no API calls)."""

from types import SimpleNamespace

import pytest

from scoreboard.correctness import SonnetJudge, judge_correctness, parse_verdict, sonnet_cost, summarise_verdicts


class FakeClient:
    """Returns the queued replies in order and remembers the last request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = self
        self.last = None

    def create(self, **kwargs):
        self.last = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.replies.pop(0))],
            usage=SimpleNamespace(input_tokens=600, output_tokens=40),
        )


# --- reading the verdict (Claude wrote these) ---


def test_parse_verdict_reads_each_grade():
    assert parse_verdict("VERDICT: CORRECT\nREASON: same steps.") == "correct"
    assert parse_verdict("VERDICT: PARTLY\nREASON: misses step 3.") == "partly"
    assert parse_verdict("VERDICT: WRONG\nREASON: different fix.") == "wrong"


def test_parse_verdict_ignores_case_and_spaces():
    assert parse_verdict("  verdict :  Partly\nreason: x") == "partly"


def test_parse_verdict_unreadable_reply_is_none():
    assert parse_verdict("I think it's mostly right.") is None
    assert parse_verdict("VERDICT: MAYBE") is None


def test_judge_sends_question_reference_and_answer_with_thinking_off():
    client = FakeClient(["VERDICT: CORRECT\nREASON: matches."])
    judge = SonnetJudge(client=client)
    r = judge_correctness(judge, "How do I unpublish?", "Go to Settings.", "Open Settings [1].")
    assert r == {"verdict": "correct", "reply": "VERDICT: CORRECT\nREASON: matches."}
    prompt = client.last["messages"][0]["content"]
    assert "How do I unpublish?" in prompt and "Go to Settings." in prompt and "Open Settings [1]." in prompt
    assert client.last["model"] == "claude-sonnet-5-5"
    assert client.last["thinking"] == {"type": "between_tools"}
    assert "temperature" not in client.last


def test_judge_tracks_tokens_and_cost():
    judge = SonnetJudge(client=FakeClient(["VERDICT: WRONG\nREASON: x", "VERDICT: WRONG\nREASON: y"]))
    judge.ask("a")
    judge.ask("b")
    assert (judge.input_tokens, judge.output_tokens) == (1200, 80)
    assert judge.cost == pytest.approx(sonnet_cost(1200, 80))
    assert sonnet_cost(1_000_000, 1_000_000) == pytest.approx(12.00)


# --- boss fight #9: summarise_verdicts (Mayank writes it) ---


def test_summary_shares_of_each_verdict():
    s = summarise_verdicts(["correct", "correct", "partly", "wrong"])
    assert s == {"judged": 4, "correct": 0.5, "partly": 0.25, "wrong": 0.25, "unreadable": 0}


def test_summary_unreadable_left_out_of_the_shares():
    s = summarise_verdicts(["correct", None, "wrong", None])
    assert s["judged"] == 2 and s["unreadable"] == 2
    assert (s["correct"], s["partly"], s["wrong"]) == (0.5, 0.0, 0.5)


def test_summary_nothing_readable():
    assert summarise_verdicts([None]) == {"judged": 0, "correct": 0.0, "partly": 0.0, "wrong": 0.0, "unreadable": 1}
    assert summarise_verdicts([]) == {"judged": 0, "correct": 0.0, "partly": 0.0, "wrong": 0.0, "unreadable": 0}


def test_summary_shares_add_up_to_one():
    s = summarise_verdicts(["correct", "partly", "partly", "wrong", "correct", "correct"])
    assert s["correct"] + s["partly"] + s["wrong"] == pytest.approx(1.0)

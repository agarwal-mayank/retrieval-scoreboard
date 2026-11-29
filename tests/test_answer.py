"""Tests for the Level 5 answer pipeline, using a fake model (no API calls)."""

from types import SimpleNamespace

import pytest

from scoreboard.answer import HaikuWriter, answer_and_judge, parse_judgement, summarise

ARTICLES = [
    {"id": "KB0001", "title": "Forgot my password", "body": "Use the reset link on the sign-in page."},
    {"id": "KB0002", "title": "Printer offline", "body": "Restart the printer."},
]


class FakeClient:
    """Returns the queued replies in order, with fixed token usage."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = self

    def create(self, **kwargs):
        assert "temperature" not in kwargs
        text = self.replies.pop(0)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )


def test_parse_judgement_counts_claims():
    assert parse_judgement("SUPPORTED: a\nUNSUPPORTED: b\nSUPPORTED: c") == (2, 1)


def test_a_cited_supported_answer():
    writer = HaikuWriter(client=FakeClient(["Use the reset link [1].", "SUPPORTED: use the reset link"]))
    r = answer_and_judge(writer, "forgot password", ARTICLES, {"KB0001"})
    assert r["abstained"] is False and r["cited"] == ["KB0001"]
    assert r["cites_correct"] and r["all_valid"]
    assert (r["supported"], r["unsupported"]) == (1, 0)
    assert r["judgement"] == "SUPPORTED: use the reset link"
    assert writer.input_tokens == 200


def test_an_abstention_is_not_judged():
    writer = HaikuWriter(client=FakeClient(["I don't know"]))
    r = answer_and_judge(writer, "parking?", ARTICLES, set())
    assert r["abstained"] is True
    assert writer.input_tokens == 100  # only one call


def test_an_uncited_answer_is_flagged():
    writer = HaikuWriter(client=FakeClient(["Restart everything."]))
    r = answer_and_judge(writer, "printer", ARTICLES, {"KB0002"})
    assert r["cited_any"] is False and r["unsupported"] is None


def test_summarise_answerable():
    records = [
        {"abstained": False, "cited_any": True, "all_valid": True, "cites_correct": True, "supported": 2, "unsupported": 0},
        {"abstained": False, "cited_any": True, "all_valid": True, "cites_correct": False, "supported": 1, "unsupported": 1},
        {"abstained": True, "cited_any": False, "all_valid": True, "cites_correct": False},
    ]
    s = summarise(records)
    assert s["abstained"] == pytest.approx(1 / 3)
    assert s["cites_correct"] == 0.5
    assert s["faithfulness"] == pytest.approx(0.75)
    assert s["fully_supported"] == 0.5

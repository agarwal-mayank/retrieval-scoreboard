"""Tests for tracing and the percentile function (percentile is written test-first)."""

import json

import pytest

from scoreboard.tracing import Tracer, percentile

ONE_TO_TEN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


# --- percentile (boss fight #8) -----------------------------------------------------

def test_p50_of_one_to_ten_is_5():
    assert percentile(ONE_TO_TEN, 50) == 5


def test_p95_of_one_to_ten_is_10():
    assert percentile(ONE_TO_TEN, 95) == 10


def test_p100_is_the_largest():
    assert percentile(ONE_TO_TEN, 100) == 10


def test_p10_of_one_to_ten_is_1():
    assert percentile(ONE_TO_TEN, 10) == 1


def test_order_of_input_does_not_matter():
    assert percentile([9, 1, 5, 3, 7], 50) == 5


def test_a_single_value():
    assert percentile([42.0], 95) == 42.0


def test_empty_values_are_an_error():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_p_outside_0_to_100_is_an_error():
    with pytest.raises(ValueError):
        percentile(ONE_TO_TEN, 0)
    with pytest.raises(ValueError):
        percentile(ONE_TO_TEN, 101)


# --- Tracer (ready) -------------------------------------------------------------------

def test_spans_are_timed_and_written(tmp_path):
    tracer = Tracer(tmp_path / "trace.jsonl")
    with tracer.span("embed_query", question="Q01"):
        pass
    lines = [json.loads(l) for l in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["step"] == "embed_query" and lines[0]["question"] == "Q01"
    assert lines[0]["ms"] >= 0


def test_a_span_is_recorded_even_if_the_step_fails(tmp_path):
    tracer = Tracer(tmp_path / "trace.jsonl")
    with pytest.raises(RuntimeError):
        with tracer.span("rerank"):
            raise RuntimeError("model down")
    assert tracer.spans[0]["step"] == "rerank"

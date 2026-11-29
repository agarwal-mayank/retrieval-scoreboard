"""Level 6: trace each step of a query and summarise latency.

A Tracer times named steps with a `with` block and writes one JSON line per
step (a "span") to a trace file, so slow steps can be found afterwards:

    tracer = Tracer("runs/traces/vector_v1.jsonl")
    with tracer.span("embed_query", question="Q01"):
        ...
"""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile of values (nearest-rank method), for 0 < p <= 100.

    Sort the values; the answer is the value at rank ceil(p / 100 * n),
    counting ranks from 1. So p50 of 1..10 is 5, p95 of 1..10 is 10.
    Raise ValueError if values is empty or p is outside (0, 100].
    """
    if not values:
        raise ValueError("No values")
    if not 0 < p <= 100:
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(values)
    rank = math.ceil(p / 100 * len(ordered))
    return ordered[rank - 1]


class Tracer:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")  # one file per run
        self.spans = []

    @contextmanager
    def span(self, step, **attributes):
        """Time the code inside the `with` block and record it as one span."""
        started = time.perf_counter()
        try:
            yield
        finally:
            record = {"step": step, "ms": round((time.perf_counter() - started) * 1000, 3), **attributes}
            self.spans.append(record)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record) + "\n")

    def latency_summary(self):
        """{step: {"count", "p50_ms", "p95_ms"}} over every span recorded so far."""
        by_step = {}
        for s in self.spans:
            by_step.setdefault(s["step"], []).append(s["ms"])
        return {
            step: {"count": len(ms), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95)}
            for step, ms in by_step.items()
        }

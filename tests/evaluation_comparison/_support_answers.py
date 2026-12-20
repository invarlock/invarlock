"""Answer availability policies and runs."""

from __future__ import annotations

from invarlock.core.scoring import UNICODE_VERSION
from invarlock.engine import make_run


def policy(kind="exact_match"):
    configuration = (
        {"unicode_version": UNICODE_VERSION}
        if kind in ("normalized_match", "token_f1")
        else {"fields": ["/answer"]}
        if kind == "json_fields"
        else {}
    )
    return {
        "format": "invarlock/comparison-policy-v1",
        "metrics": [
            {
                "name": kind,
                "kind": kind,
                "configuration": configuration,
                "direction": "higher",
                "unit": "score",
                "aggregation": "mean",
                "minimum_count": 1,
                "maximum_regression": 1,
                "maximum_interval_width": 2,
            }
        ],
        "slices": [],
    }


def run(output, *, expected="answer", error=None):
    return make_run(
        [
            {
                "id": str(i),
                "input": "question",
                "expected": expected,
                "output": output,
                "error": error,
                "metadata": {"group": str(i)},
            }
            for i in range(2)
        ],
        source={"name": "fixture", "version": "1"},
        run_id="answers",
        artifact_digest="sha256:" + "1" * 64,
    )

"""Review metrics, rating changes and embedded case indexes."""

from __future__ import annotations

import html
import json
import re
from dataclasses import replace

from invarlock.report_insights import judge_review
from invarlock.report_presentation import IntervalView, MetricView, ScoreView

A, B = "a" * 64, "b" * 64


def _review(ratings, bindings, *, direction="higher", outputs=None, shared=False):
    units = [{"case_id": k, "unit_id": "shared" if shared else k} for k in ratings]
    plan = {"sampling": {"case_units": units}}
    if bindings is not None:
        plan["answer_bindings"] = [
            {
                "case_id": key,
                "baseline_answer_sha256": A,
                "subject_answer_sha256": answer,
                "baseline_request_sha256": B,
                "subject_request_sha256": request,
            }
            for key, (answer, request) in bindings.items()
        ]
    trials = [
        {
            "case_id": key,
            "side": side,
            "status": "complete",
            "parse": {"value": str(value)},
        }
        for key, pair in ratings.items()
        for side, values in zip(("baseline", "subject"), pair, strict=True)
        for value in values
    ]
    analysis = {"decision": "pass", "counts": {"repetitions": 2}}
    return judge_review(
        plan,
        {"direction": direction},
        analysis,
        trials,
        {key: {} for key in ratings},
        outputs=outputs,
    )[0]


def metric(**changes):
    value = MetricView(
        name="Word match",
        scope="overall",
        decision="pass",
        baseline="5%",
        candidate="6%",
        change="+1 pp",
        count="400",
        explanation="Recorded comparison",
        scores=ScoreView("accuracy", 0.05, 0.06, "higher"),
        interval=IntervalView(
            -1.444, 3.526, 1, -2, "Paired interval", "pp", "minimum", 0
        ),
    )
    return replace(value, **changes)


def index(body):
    return json.loads(
        html.unescape(re.search(r"<template>(.*?)</template>", body, re.S).group(1))
    )

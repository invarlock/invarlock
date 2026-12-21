from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal as D
from typing import TypedDict

import pytest

from invarlock.judge_measurements.analysis import (
    JudgeAnalysisPolicy,
    _interval_decision,
)
from invarlock.judge_measurements.statistics import Direction
from tests._policy_boundary_support import check_boundaries
from tests.judge_measurements.support import _analyze, _bundle, _retain


class _Thresholds(TypedDict, total=False):
    allowed_degradation: D
    maximum_interval_width: D
    minimum_units: int
    subject_bound: D


@pytest.mark.parametrize("direction", ["higher", "lower"])
def test_complete_judge_analysis_boundaries_and_pairwise_conjunction(
    direction: Direction,
) -> None:
    plan, data = _bundle(groups=tuple(f"u{i}" for i in range(64)))
    for trial in data["trials"]:
        value = int(trial["case_id"].split("-")[1]) % 2
        rating = "correct" if value else "incorrect"
        trial["parse"]["rating"] = rating
        trial["parse"]["value"] = str(value)
        response = trial["attempts"][0]["response"]
        assert response is not None
        text = json.dumps({"rating": rating}, separators=(",", ":"))
        response["text"] = text
        response["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    _retain(data)
    defaults = JudgeAnalysisPolicy(
        direction=direction,
        allowed_degradation=D(1),
        maximum_interval_width=D(2),
        minimum_units=1,
        subject_bound=D(0) if direction == "higher" else D(1),
    )
    result = _analyze(plan, data, defaults)
    assert result.decision == "pass"
    effect, subject = result.effect_interval, result.subject_interval
    assert effect is not None and subject is not None
    limits = {
        "allowed_degradation": -effect.lower if direction == "higher" else effect.upper,
        "maximum_interval_width": max(
            effect.upper - effect.lower, subject.upper - subject.lower
        ),
        "minimum_units": 64,
        "subject_bound": subject.lower if direction == "higher" else subject.upper,
    }
    # Replay each inclusive boundary and a joint failure through the public path.
    # The other neighbors change only thresholds on the same two intervals.
    replay: list[Mapping[str, object]] = [{key: value} for key, value in limits.items()]
    replay.append(
        {
            "minimum_units": 65,
            "maximum_interval_width": limits["maximum_interval_width"] - D("1e-15"),
        }
    )

    def accepts(changes: _Thresholds) -> bool:
        policy = replace(defaults, **changes)
        gates, decision, reasons = _interval_decision(effect, subject, policy)
        if changes in replay:
            replay.remove(changes)
            complete = _analyze(plan, data, policy)
            assert (complete.gates, complete.decision, complete.reasons) == (
                gates,
                decision,
                reasons,
            )
        return decision == "pass"

    check_boundaries(
        limits,
        accepts,
        relaxing_down={"minimum_units", "subject_bound"}
        if direction == "higher"
        else {"minimum_units"},
    )
    assert not replay, "missing full analysis at a policy boundary"

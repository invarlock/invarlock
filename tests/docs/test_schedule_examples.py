"""Check the worked schedule, policy and chart against their inputs."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml
from markdown_it import MarkdownIt

from invarlock.core.schedule_preparation import (
    LocalDatasetRequest,
    prepare_local_evaluation_schedule_bytes,
)

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/user-guide/schedule-and-policy.md"


def test_schedule_is_derived_from_the_documented_jsonl_and_mapping() -> None:
    blocks = [
        token
        for token in MarkdownIt().parse(GUIDE.read_text(encoding="utf-8"))
        if token.type == "fence"
    ]
    source = next(token.content for token in blocks if token.info == "jsonl")
    mapping = next(token.content for token in blocks if token.info == "yaml")
    prepared = next(token.content for token in blocks if token.info == "json")
    dataset = yaml.safe_load(mapping)["dataset"]
    dataset["path"] = Path(dataset["path"])
    schedule = prepare_local_evaluation_schedule_bytes(
        LocalDatasetRequest(**dataset), source.encode("utf-8")
    )
    assert schedule.to_payload() == json.loads(prepared)


def test_loss_ratio_examples_check_both_interval_limits() -> None:
    section = GUIDE.read_text(encoding="utf-8").split("## Normalized-NLL policy", 1)[1]
    section = section.split("\n## ", 1)[0]
    policy = json.loads(
        section.split("```json\n", 1)[1].split("```", 1)[0], parse_float=Decimal
    )
    limits = policy["resolved_policy"]["metrics"]["normalized_nll_per_utf8_byte"]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    assert rows
    failures = set()
    for row in rows:
        point, interval, width, outcome = (
            cell.strip(" `") for cell in row.strip("|").split("|")
        )
        low, high = map(Decimal, interval.strip("[]").split(","))
        assert low <= Decimal(point) <= high
        assert Decimal(width) == high - low
        over_limit = high > limits["ratio_max"]
        too_wide = high - low > limits["maximum_interval_width_ratio"]
        assert outcome.split()[0] == ("Fail" if over_limit or too_wide else "Pass"), row
        failures.add((over_limit, too_wide))
    assert {(False, False), (True, False), (False, True)} <= failures


def test_paired_chart_matches_retained_report_and_uses_one_scale() -> None:
    report_path = (
        ROOT
        / "examples/evaluator-qualification/signed-transactions"
        / "gemma4-lm-evaluation-harness/evidence/reports/evaluation.report.json"
    )
    report = json.loads(report_path.read_bytes())
    paired = report["paired_binary"]
    gains = paired["baseline_fail_subject_pass"]
    losses = paired["baseline_pass_subject_fail"]
    ties = paired["both_pass"] + paired["both_fail"]
    svg = ElementTree.parse(ROOT / "docs/assets/user-guide-pairing-contract.svg")
    labels = " ".join(svg.getroot().itertext())
    assert f"{gains} gains · {losses} losses · {ties} unchanged" in labels
    assert f"{report['record_count']} cases" in labels
    for side, correct in (("baseline", losses), ("subject", gains)):
        assert f"{paired['both_pass'] + correct} correct" in labels
        assert f"{report[side]['mean_score'] * 100:g}%" in labels
    assert report["verdict"] == "fail" and "Rejected" in labels
    assert (
        report["sample_qualification"]["passed"] and report["side_accuracy"]["passed"]
    )
    comparison = report["comparison"]
    assert f"Limit {comparison['minimum']:g}".replace("-", "−") in labels
    bounds = report["uncertainty"]

    def x(name: str, attr: str = "x1") -> float:
        marker = svg.find(f".//*[@id='{name}']")
        assert marker is not None
        return float(marker.attrib[attr])

    # The two labelled reference lines define the percentage-point scale.
    zero = x("no-change")
    unit = (x("limit") - zero) / comparison["minimum"]
    assert unit > 0
    for value, coordinate in (
        (bounds["lower"], x("interval")),
        (bounds["upper"], x("interval", "x2")),
        (comparison["value"], x("estimate", "cx")),
    ):
        assert coordinate == pytest.approx(zero + unit * value, abs=0.01)
        assert f"{value:+.2f}".replace("-", "−").rstrip("0").rstrip(".") in labels

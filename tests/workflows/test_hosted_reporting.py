"""Retained service usage is distinct from local planning and unavailable usage."""

import pytest

from invarlock.workflows import diagnostics, policy, report
from invarlock.workflows.contracts import PLAN_V2, SIDES, Doc, digest


def _session(*finishes: str) -> Doc:
    answer = '{"ready":true}'
    events: list[Doc] = []
    for finish in finishes:
        reported = finish in ("stop", "length")
        inputs = 41 if reported else 0
        events.append(
            {
                "history": digest(len(events)),
                "reply": {
                    "text": answer if reported else "",
                    "finish": finish,
                    "input_tokens": 8193 if finish == "context" else inputs,
                    "output_tokens": 7 if reported else 0,
                    "elapsed_ms": 0 if finish == "context" else 67,
                    "service": {
                        "response": digest(answer),
                        "completion_id": digest("test"),
                    }
                    if reported
                    else None,
                },
            }
        )
    return {
        "events": events,
        "stop": "answer" if finishes[-1] == "stop" else finishes[-1],
        "answer": answer if finishes[-1] == "stop" else None,
        "attempts": 1,
        "invalid": False,
        "shard": "subject.json",
    }


def _review(*sessions: Doc, baseline: str = "synthetic") -> tuple[Doc, Doc]:
    rule = {"kind": "structured", "expected": {"ready": True}, "unordered": []}
    variants = [
        {"id": str(i), "grade": rule, "tools": {}} for i in range(len(sessions))
    ]
    workflow = {
        "id": "form",
        "metric": "success",
        "unit": "fraction",
        "direction": "higher",
        "meaning": "Ready flag matches",
        "aggregation": "all",
        "grouping": "one case",
        "policy": {
            "role": "must_pass",
            "minimum_units": 1,
            "margin": 0,
            "maximum_width": 1,
            "coverage": 1,
        },
        "rating": None,
        "scenarios": [
            {"id": "a", "critical": False, "unit": "a", "variants": variants}
        ],
    }
    plan = {
        "format": PLAN_V2,
        "run_id": "example",
        "family": 2,
        "alpha": 0.05,
        "baseline": {"provider": baseline},
        "subject": {"provider": "hosted_chat"},
        "judge": None,
        "runner": None,
        "workflows": [workflow],
    }
    records: Doc = {"checks": {}, "baseline": {}, "subject": {}}
    for i, session in enumerate(sessions):
        slot = f"form/a/{i}"
        base = _session("stop")
        if baseline != "hosted_chat":
            del base["events"][0]["reply"]["service"]
        records["baseline"][slot] = base
        records["subject"][slot] = session
    profile = policy.analyze(plan, records)
    profile.update(review=digest(profile), deployments={s: plan[s] for s in SIDES})
    return profile, diagnostics.explain(profile, plan, records)


def test_context_estimate_never_counts_as_service_usage() -> None:
    profile, extra = _review(
        _session("stop"), _session("stop", "context"), _session("cancelled")
    )
    workflow = profile["workflows"][0]
    subject = workflow["counts"]["subject"]
    assert subject["input_tokens"] == 82
    assert subject["output_tokens"] == 14
    assert subject["latency_ms"] == 201
    assert subject["service_reported_turns"] == 2
    assert subject["service_withheld_turns"] == subject["service_unknown_turns"] == 1
    assert workflow["variants"][1]["subject"]["input_tokens"] == 41
    assert workflow["variants"][1]["subject"]["service_withheld_turns"] == 1
    assert "service_reported_turns" not in workflow["counts"]["baseline"]
    assert profile["billed_cost"] is profile["owner_decision"] is None
    usage = extra["paired_usage"]["form"]
    assert usage["included_ids"] == ["form/a/0"]
    assert usage["subject"]["service_reported_turns"] == 1
    assert usage["subject"]["input_tokens"] == 41
    assert usage["subject"]["reply_ms"] == 67
    assert usage["subject"]["clock"] == "client_wall"
    assert usage["subject"]["token_basis"] == "service_reported"
    assert usage["subject"]["tokenizer"] is usage["billed_cost"] is None
    assert usage["baseline"]["token_basis"] == "synthetic"
    lines = " ".join(report.workflow_lines(extra, "form"))
    assert "service-reported tokens" in lines and "summed client wall time" in lines
    assert "synthetic counts" in lines and "8193" not in lines


@pytest.mark.parametrize(
    "finish", ["context", "infrastructure", "timeout", "cancelled"]
)
def test_no_usage_report_is_unknown_even_if_the_record_has_numbers(finish: str) -> None:
    profile, extra = _review(_session(finish))
    workflow = profile["workflows"][0]
    row = workflow["variants"][0]
    for subject in (row["subject"], workflow["counts"]["subject"]):
        assert subject["input_tokens"] is subject["output_tokens"] is None
        assert subject["service_reported_turns"] == 0
        assert subject["service_unknown_turns"] == int(finish != "context")
        assert subject["service_withheld_turns"] == int(finish == "context")
    assert extra["paired_usage"]["form"]["subject"]["input_tokens"] is None
    text = report.observation_lines(extra["variants"][row["id"]], row)[1]
    assert ("locally withheld" if finish == "context" else "usage unknown") in text
    assert "8193" not in text


def test_hosted_notices_name_only_service_roles_and_keep_local_clock() -> None:
    profile, extra = _review(_session("stop"), baseline="vllm_offline")
    notes = " ".join(report.notices(profile))
    assert "Hosted chat · subject" in notes and "Synthetic measurements" not in notes
    assert "hidden weights" in notes and "client wall time" in notes
    assert "Billed cost is unknown" in notes and "comparable" in notes
    baseline = extra["paired_usage"]["form"]["baseline"]
    assert (
        baseline["token_basis"] == "tokenizer" and baseline["clock"] == "batch_elapsed"
    )
    profile, _ = _review(_session("length"), baseline="hosted_chat")
    assert "Hosted chat · baseline, subject" in " ".join(report.notices(profile))
    assert profile["workflows"][0]["counts"]["subject"]["output_tokens"] == 7


def test_late_service_reply_retains_usage_without_a_grade() -> None:
    session = _session("stop")
    session.update(stop="timeout", answer=None)
    profile, extra = _review(session)
    workflow = profile["workflows"][0]
    detail = workflow["variants"][0]["subject"]
    assert detail["score"] is None and detail["status"] == "timeout"
    assert detail["service_reported_turns"] == 1
    assert detail["service_unknown_turns"] == 0
    assert detail["input_tokens"] == 41 and detail["output_tokens"] == 7
    assert workflow["counts"]["subject"]["completed"] == 0
    assert workflow["counts"]["subject"]["latency_ms"] == 67
    usage = extra["paired_usage"]["form"]
    assert usage["included"] == 0 and usage["subject"]["reply_ms"] is None
    assert usage["subject"]["service_reported_turns"] is None

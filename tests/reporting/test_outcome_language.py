"""The same policy vocabulary must work without implying recipient approval."""

from dataclasses import replace

import pytest

from invarlock.report_facts import generated_facts, is_owner_exception
from invarlock.report_presentation import (
    ReportView,
    _tone,
    decision_label,
    decision_reading,
    render_html,
    render_markdown,
)
from invarlock.report_verification import verification_facts


@pytest.fixture
def recorded():
    return ReportView(
        title="Release comparison",
        family="Runtime evaluation",
        decision="pass",
        summary="Paired comparison",
        metrics=(),
        assurance=(("Bundle integrity", "Signature checked"),),
    )


@pytest.mark.parametrize(
    "outcome,label,tone",
    [
        ("pass", "Policy satisfied", "pass"),
        ("fail", "Policy not met", "fail"),
        ("regression", "Policy not met", "fail"),
        ("insufficient_evidence", "More evidence needed", "insufficient"),
        ("unknown", "Decision unavailable", "unavailable"),
    ],
)
def test_policy_is_distinct_from_verification_and_owner_choice(
    recorded, outcome, label, tone
):
    view = replace(recorded, decision=outcome)
    facts = dict(generated_facts(view))
    assert decision_label(outcome) == label
    assert _tone(outcome) == tone
    assert facts["Recorded policy result"] == label + ". This is not release approval."
    assert facts["Recipient verification"].startswith("Not performed")
    assert "Owner decision" not in facts
    assert not is_owner_exception("rejected", outcome)
    assert is_owner_exception("accepted", outcome) is (outcome != "pass")
    for text in (render_html(view), render_markdown(view)):
        assert label in text
        assert decision_reading(outcome) in text


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
def test_snapshot_states_keep_scope_and_do_not_grant_release(accepted, fresh):
    snapshot = {
        "accepted": accepted,
        "mode": "fresh component verification" if fresh else "retained receipt",
        "recorded_verdict": "pass" if accepted else "fail",
        "verifier_identity": "recipient",
        "receipt_check_time": "2026-01-01T00:00:00Z",
        "independent_inputs_sha256": "a" * 64,
        "policy_file_sha256": "b" * 64,
    }
    facts = dict(verification_facts(snapshot))
    scope = "Fresh component" if fresh else "Authenticated historical"
    outcome = "acceptance" if accepted else "rejection"
    assert facts["Recipient verification"].startswith(f"{scope} {outcome}.")
    assert "freshness are not established" in facts["Trust snapshot"]
    assert "Owner decision" not in facts

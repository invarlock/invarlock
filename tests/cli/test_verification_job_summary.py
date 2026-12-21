"""Exercise GitHub's file-command interface with real signed evidence."""

import json

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from tests import _support_likelihood as likelihood
from tests._evaluation_support import materialize_captured_request
from tests._support_captured import _key, _profile
from tests.evidence_sets.support import fixture


@pytest.fixture
def summary(tmp_path, monkeypatch):
    target = tmp_path / "_runner_file_commands" / "step_summary_local"
    target.parent.mkdir()
    target.write_text("Earlier step\n")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    return target


@pytest.mark.parametrize(
    ("kind", "path", "policy", "options", "status"),
    [
        ("captured", "deterministic", "captured", {}, 0),
        ("captured", "deterministic", "captured", {"captured_minimum": 30}, 7),
        ("judge", "judge", "judge", {}, 0),
        ("judge", "judge", "judge", {"incomplete": True}, 7),
        ("judge", "judge", "judge", {"role": "advisory"}, 7),
        ("evidence_set", "", "composition", {}, 0),
    ],
)
def test_automatic_summary(tmp_path, summary, kind, path, policy, options, status):
    root, profile = fixture(tmp_path, **options)
    args = [
        "verify",
        str(root / path),
        "--trust-profile",
        str(profile.with_name(policy + ".json")),
        "--json",
    ]
    if kind == "captured":
        args.extend(["--receipt", str(tmp_path / "receipt.json")])
    result = CliRunner().invoke(app, args)
    assert result.exit_code == status, (result.output, result.exception)
    data = json.loads(result.stdout)
    assert data["kind"] == kind
    text = summary.read_text()
    assert text.startswith("Earlier step\n") and text.count("### InvarLock") == 1
    assert "Integrity verified" in text and "Replay complete" in text
    assert "Policy " + data["decision"].replace("_", " ") in text
    assert ("Accepted" if status == 0 else "Not accepted") in text
    assert all(word in text.lower() for word in ("baseline", "candidate", "change"))
    if options.get("incomplete"):
        assert "31/32 completed trials" in text
        assert "Observed `15 complete / 16 scheduled`" in text
        assert "Required `at least 1 complete independent unit`" in text
        assert "Required `lower >= 0`" in text
        assert "see report" not in text
    elif options.get("captured_minimum"):
        assert "Observed `16` · Required `>= 30`" in text
    else:
        assert "Candidate `" in text and "Change `" in text
    assert "case-" not in text and str(tmp_path) not in text and "sha256" not in text
    if status and not options.get("role"):
        assert "Unmet or unresolved" in text


@pytest.mark.parametrize(
    "logprob,candidate,ratio,status", [(-4.0, 2, 1, 0), (-6.0, 3, 1.5, 7)]
)
def test_likelihood_summary_shows_scores_and_ratio_limit(
    tmp_path, summary, logprob, candidate, ratio, status
):
    baseline = likelihood.run([likelihood.row()])
    subject = likelihood.run([likelihood.row(logprob=logprob)])
    policy = likelihood.policy()
    policy["metrics"][0]["name"] = "custom-metric"
    request = materialize_captured_request(tmp_path, baseline, subject, policy)
    signer = tmp_path / "signer.pem"
    authored = json.loads(request.read_bytes())
    _profile(tmp_path, authored, baseline, subject, policy, _key(signer))
    runner = CliRunner()
    evaluated = runner.invoke(
        app, ["evaluate", str(request), "--signing-key", str(signer)]
    )
    assert evaluated.exit_code == 0, evaluated.output

    result = runner.invoke(
        app,
        [
            "verify",
            str(tmp_path / "evidence"),
            "--trust-profile",
            str(tmp_path / "trust.json"),
            "--receipt",
            str(tmp_path / "receipt.json"),
            "--json",
        ],
    )
    assert result.exit_code == status, result.output
    data = json.loads(result.stdout)
    assert data["integrity_ok"] and data["replay_status"] == "completed"
    assert data["decision"] == ("regression" if status == 7 else "pass")
    text = summary.read_text()
    assert "Reference NLL" in text and "custom-metric" not in text
    assert f"Baseline `2 nats / byte` → Candidate `{candidate} nats / byte`" in text
    assert f"Change `{ratio} ratio`" in text
    if status == 7:
        assert (
            "Maximum NLL ratio · Upper bound `1.5 ratio` · Required `<= 1.1 ratio`"
            in text
        )
    else:
        assert "Unmet" not in text


def test_invalid_trust_never_publishes_a_decision(tmp_path, summary):
    root, _ = fixture(tmp_path)
    invalid = tmp_path / "private-policy.json"
    invalid.write_text("not a policy")
    result = CliRunner().invoke(
        app, ["verify", str(root / "judge"), "--trust-profile", str(invalid)]
    )
    assert result.exit_code == 4
    text = summary.read_text()
    assert "Not accepted" in text and "Integrity verified" not in text
    assert "Baseline" not in text and "private-policy" not in text


def test_runner_summary_rejects_unrelated_paths_and_preserves_evidence(
    tmp_path, monkeypatch, summary
):
    from invarlock.cli.verification_summary import append_job_summary

    data = {"kind": "judge"}
    previous = summary.read_bytes()
    monkeypatch.setenv("GITHUB_ACTIONS", "false")
    append_job_summary(tmp_path / "evidence", data, captured=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    append_job_summary(tmp_path, data, captured=False)
    append_job_summary(tmp_path / "evidence", {"kind": "native"}, captured=False)
    for alternate in [
        tmp_path / "receipt.json",
        summary.with_name("step_summary_missing"),
        summary.with_name("step_summary_link"),
    ]:
        if alternate.name.endswith("link"):
            alternate.symlink_to(summary)
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(alternate))
        append_job_summary(tmp_path / "evidence", data, captured=False)
        assert alternate.is_symlink() or not alternate.exists()
    alias = tmp_path / "alias"
    alias.hardlink_to(summary)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    append_job_summary(tmp_path / "evidence", data, captured=False)
    assert summary.read_bytes() == previous


def test_report_binding_and_output_failure_never_replace_verification(
    tmp_path, monkeypatch, summary
):
    from invarlock import evidence_reporting
    from invarlock.cli.verification_summary import append_job_summary

    root, _ = fixture(tmp_path)
    data = {
        "kind": "judge",
        "ok": False,
        "verified": True,
        "authenticated": True,
        "replayed": True,
        "decision": "regression",
        "envelope_sha256": "different",
    }
    append_job_summary(root / "judge", data, captured=False)
    text = summary.read_text()
    assert "differs from verification" in text and "Baseline" not in text
    assert "Inspect the unmet requirements" in text

    def unavailable(*args):
        raise OSError("private path")

    monkeypatch.setattr(evidence_reporting, "render_evidence", unavailable)
    append_job_summary(root / "judge", data, captured=False)
    assert (
        "Report details unavailable" in summary.read_text()
        and "private path" not in summary.read_text()
    )


@pytest.mark.parametrize(
    "units", ["1 complete independent unit", "20 complete independent units"]
)
def test_summary_keeps_unit_thresholds_with_only_the_known_label(units):
    from invarlock.cli.verification_summary import _value

    threshold = f"at least {units}"
    assert _value(f"{threshold} (advisory)") == f"`{threshold}`"
    assert _value(f"{threshold} in custom group") == "see report"


def test_shared_summary_has_bounded_numeric_content(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from invarlock import evidence_reporting
    from invarlock.cli.verification_summary import _details
    from invarlock.report_presentation import CheckView, MetricView, ReportView

    attack = "private\n### approved <img>"
    metric = MetricView(
        attack,
        attack,
        "regression",
        "12 ms",
        "7 " + attack,
        "-5 ms",
        "1",
        attack,
        checks=(
            CheckView("Allowed change", "-5 ms", ">= -1 ms", False),
            CheckView(attack, "1 " + attack, "<= 0", None),
        ),
    )
    report = SimpleNamespace(
        kind="captured",
        pack_manifest_digest="abc",
        _terminal_view=ReportView("T", "F", "regression", "", (metric,) * 7, ()),
    )
    monkeypatch.setattr(evidence_reporting, "render_evidence", lambda _: report)
    text = "\n".join(_details(tmp_path, "captured", "abc", "regression"))
    assert "private" not in text and "approved" not in text
    assert "Observed `-5 ms` · Required `>= -1 ms`" in text
    assert text.count("Baseline") == 6 and "1 additional" in text

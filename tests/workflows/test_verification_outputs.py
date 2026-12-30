"""A recipient can sign a receipt and render the same verified result in one pass."""

import json

from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.cli.app import app
from invarlock.workflows import evidence
from invarlock.workflows.contracts import read


def test_verify_incomplete_review_keeps_workflow_error_contract(tmp_path):
    plan, trust, key = generate(tmp_path, selection=["intake"], reject=True)
    cli = CliRunner()
    published = cli.invoke(
        app,
        [
            "evaluate",
            str(plan),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
        ],
    )
    assert published.exit_code == 0, published.stdout
    folder = tmp_path / "evidence"
    command = ["verify", str(folder), "--trust-profile", str(trust), "--json"]
    good = cli.invoke(app, command)
    assert good.exit_code == 0, good.stdout
    profile = json.loads(good.stdout)
    assert profile["verified"] is True and profile["policy_result"] == "regression"
    assert profile["owner_decision"] is None

    def rejected():
        bad = cli.invoke(app, command)
        assert bad.exit_code == 4, bad.stdout
        failure = json.loads(bad.stdout)
        assert failure["verified"] is False and failure["error"]
        assert "policy_result" not in failure and "owner_decision" not in failure

    index = folder / "workflow.json"
    index.rename(tmp_path / "saved-index.json")
    rejected()
    (folder / "plan.json").rename(tmp_path / "saved-plan.json")
    rejected()
    index.symlink_to("missing-index.json")
    rejected()


def test_workflow_preflight_flag_is_explicit(tmp_path):
    plan, trust, key = generate(tmp_path, selection=["intake"])
    args = [
        "evaluate",
        str(plan),
        "--workflow-trust",
        str(trust),
        "--parallel-preflight",
        "--json",
    ]
    runner = CliRunner()
    invalid = runner.invoke(app, [*args, "--signing-key", str(key)])
    assert invalid.exit_code == 2
    assert json.loads(invalid.stdout)["verified"] is False
    assert not (tmp_path / "journal").exists()
    result = runner.invoke(app, [*args, "--preflight"])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout) == workflows.preflight(plan, trust)


def test_verified_outputs_share_one_replay(tmp_path, monkeypatch):
    plan, trust, key = generate(
        tmp_path, selection=["intake", "writing"], reject=True, compact=True
    )
    _, _, verifier = generate(tmp_path / "verifier", selection=["intake"])
    folder = tmp_path / "review"
    journal = tmp_path / "journal"
    for role in ("baseline", "subject", "checks", "judge"):
        workflows.collect(plan, trust, key, journal, role)
    profile = workflows.publish(plan, trust, key, journal, folder)
    assert profile["verified"] and profile["policy_result"] == "regression"
    page, insights, receipt = (
        tmp_path / name for name in ("view.html", "profile.json", "verification.json")
    )
    runner = CliRunner()
    command = ["verify", str(folder), "--trust-profile", str(trust)]
    sign = [
        "--verifier-signing-key",
        str(verifier),
        "--verifier-identity",
        "reviewer",
        "--receipt",
        str(receipt),
    ]
    outputs = ["--html", str(page), "--insights", str(insights)]
    for invalid in (
        ["--html", str(folder / "bad.html")],
        ["--html", str(receipt)],
        ["--html", str(page), "--insights", str(page)],
    ):
        failure = runner.invoke(app, [*command, *sign, *invalid, "--json"])
        assert failure.exit_code == 4, failure.stdout
        assert json.loads(failure.stdout)["verified"] is False
        assert not page.exists() and not receipt.exists()
    calls = []
    verify = evidence._verified

    def track(*args):
        calls.append(args)
        return verify(*args)

    monkeypatch.setattr(evidence, "_verified", track)
    result = runner.invoke(app, [*command, *sign, *outputs, "--json"])
    assert result.exit_code == 0, result.stdout
    assert len(calls) == 1
    assert json.loads(result.stdout) == read(insights) == profile
    pin = read(receipt)["body"]["signing_key_fingerprint"]
    assert workflows.verify_receipt(folder, trust, receipt, pin, "reviewer") == profile
    other = tmp_path / "standalone.html"
    assert workflows.render_report(folder, trust, html=other) == profile
    assert page.read_bytes() == other.read_bytes()
    plain = runner.invoke(app, [*command, "--html", str(tmp_path / "plain.html")])
    assert plain.exit_code == 0 and "Policy regression" in plain.stdout
    shard = next(folder.glob("baseline-*.json"))
    shard.write_bytes(shard.read_bytes() + b" ")
    invalid_path = tmp_path / "bad.json"
    failure = runner.invoke(app, [*command, "--insights", str(invalid_path), "--json"])
    assert failure.exit_code == 4 and not invalid_path.exists()
    assert json.loads(failure.stdout)["verified"] is False


def test_explicit_check_workers_stays_in_cpu_stage(tmp_path):
    plan, trust, key = generate(tmp_path, selection=["repair", "identification"])
    journal = tmp_path / "journal"
    runner = CliRunner()
    command = [
        "evaluate",
        str(plan),
        "--workflow-trust",
        str(trust),
        "--signing-key",
        str(key),
        "--json",
    ]
    for args in (
        [],
        ["--preflight"],
        ["--workflow-stage", "baseline"],
        ["--workflow-stage", "judge"],
    ):
        result = runner.invoke(app, [*command, *args, "--check-workers", "2"])
        assert result.exit_code == 2, result.stdout
        assert json.loads(result.stdout)["verified"] is False
        assert not journal.exists()
    for n in ("0", "17"):
        result = runner.invoke(
            app, [*command, "--workflow-stage", "checks", "--check-workers", n]
        )
        assert result.exit_code == 2
        assert not journal.exists()
    for side in ("baseline", "subject"):
        workflows.collect(plan, trust, key, journal, side)
    result = runner.invoke(
        app, [*command, "--workflow-stage", "checks", "--check-workers", "2"]
    )
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["complete"]
    workflows.collect(plan, trust, key, journal, "judge")
    profile = workflows.publish(plan, trust, key, journal, tmp_path / "evidence")
    assert profile["verified"] and profile["policy_result"] == "pass"

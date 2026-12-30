"""Late workflow output errors preserve the completed evidence check."""

import errno
import json
import os

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import captured_contracts, workflows
from invarlock.cli.app import app
from invarlock.workflows import evidence
from invarlock.workflows.contracts import read


@pytest.fixture
def review(tmp_path):
    plan, trust, key = generate(
        tmp_path, selection=["intake"], reject=True, compact=True
    )
    _, verifier, reviewer = generate(tmp_path / "signer", selection=["intake"])
    cli = CliRunner()
    evaluation = cli.invoke(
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
    assert evaluation.exit_code == 0, evaluation.stdout
    folder = tmp_path / "evidence"
    args = [str(folder), "--trust-profile", str(trust)]
    sign = ["--verifier-signing-key", str(reviewer), "--verifier-identity", "recipient"]
    return cli, args, sign, read(verifier)["signer"], workflows.verify(folder, trust)


def test_nested_output_files_fail_before_signing_or_rendering(review, tmp_path):
    cli, args, sign, _, profile = review
    root = tmp_path / "new"
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    receipt, page = root / "receipt", root / "page"
    verify = ["verify", *args, *sign, "--receipt"]
    for command in (
        [*verify, root, "--html", page],
        [*verify, receipt, "--insights", root],
        ["report", *args, "--html", root, "--insights", alias / "new" / "view"],
    ):
        result = cli.invoke(app, [*map(str, command), "--json"])
        assert result.exit_code == 4, result.stdout
        assert json.loads(result.stdout)["verified"] is False
        assert not root.exists()

    result = cli.invoke(app, [*verify, str(receipt), "--html", str(page), "--json"])
    assert result.exit_code == 0 and json.loads(result.stdout) == profile
    assert receipt.is_file() and page.is_file()


@pytest.mark.parametrize(
    "command,failed",
    [
        ("verify", "receipt"),
        ("verify", "html"),
        ("verify", "insights"),
        ("report", "html"),
        ("report", "insights"),
    ],
)
def test_real_write_failure_preserves_confirmed_files(
    review, tmp_path, monkeypatch, command, failed
):
    cli, args, sign, pin, profile = review
    names = ["html", "insights"]
    if command == "verify":
        names.insert(0, "receipt")
        args.extend(sign)
    else:
        args.extend(
            ["--explain", "--case-id", profile["workflows"][0]["variants"][0]["id"]]
        )
    blocked = tmp_path / "private-file-marker"
    blocked.write_text("private-content")
    outputs = {name: (blocked if name == failed else tmp_path) / name for name in names}
    for name, path in outputs.items():
        args.extend(["--" + name, str(path)])
    calls = []
    replay = evidence._verified

    def track(*items):
        calls.append(1)
        return replay(*items)

    monkeypatch.setattr(evidence, "_verified", track)
    result = cli.invoke(app, [command, *args, "--json"])
    assert result.exit_code == 1, result.stdout
    assert len(calls) == 1
    assert "private-" not in result.stdout and str(tmp_path) not in result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and payload["verified"] is True
    assert (
        payload["policy_result"] == "regression" and payload["owner_decision"] is None
    )
    assert payload["requested_outputs"] == names and payload["failed_output"] == failed
    written = names[: names.index(failed)]
    assert payload["written_outputs"] == written
    assert [name for name, file in outputs.items() if file.exists()] == written
    assert blocked.read_text() == "private-content"
    if "receipt" in written:
        assert (
            workflows.verify_receipt(
                tmp_path / "evidence",
                tmp_path / "trust.json",
                outputs["receipt"],
                pin,
                "recipient",
            )
            == profile
        )
    if "html" in written:
        assert "Policy regression" in outputs["html"].read_text()


@pytest.mark.parametrize("command", ["verify", "report"])
def test_invalid_trust_does_not_disclose_recipient_filename(review, tmp_path, command):
    cli, args, _, _, _ = review
    trust = tmp_path / "private-trust-marker.json"
    args[-1] = str(trust)
    for raw in (b"private-content", b"x" * 65537):
        trust.write_bytes(raw)
        result = cli.invoke(app, [command, *args, "--json"])
        assert result.exit_code == 4
        failure = json.loads(result.stdout)
        assert failure["verified"] is False and "trust" in failure["error"]
        assert "private-" not in result.stdout


def test_publish_warns_when_parent_sync_fails_after_rename(
    review, tmp_path, monkeypatch
):
    cli, _, _, _, profile = review
    out = tmp_path / "private-destination"
    sync = os.fsync

    def interrupted(fd):
        if out.exists() and os.path.samestat(os.fstat(fd), tmp_path.stat()):
            raise OSError(errno.EIO, "private-device-marker")
        return sync(fd)

    args = [
        "evaluate",
        str(tmp_path / "plan.json"),
        "--workflow-trust",
        str(tmp_path / "trust.json"),
        "--signing-key",
        str(tmp_path / "signing.pem"),
        "--workflow-stage",
        "publish",
        "--output",
        str(out),
        "--json",
    ]
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupted)
        result = cli.invoke(app, args)
    assert result.exit_code == 2, result.stdout
    failure = json.loads(result.stdout)
    assert failure["verified"] is False and "policy_result" not in failure
    assert "destination retained" in failure["error"].lower()
    assert "verify before retrying" in failure["error"].lower()
    assert "private-" not in result.stdout
    assert workflows.verify(out, tmp_path / "trust.json") == profile


@pytest.mark.parametrize("json_out", [True, False])
def test_post_commit_error_does_not_confirm_a_file_by_existence(
    review, tmp_path, monkeypatch, json_out
):
    cli, args, sign, _, _ = review
    receipt, page = tmp_path / "private-receipt", tmp_path / "private-page"
    write = captured_contracts.write_file_no_replace

    def interrupted(path, raw):
        write(path, raw)
        raise OSError("private-error-marker")

    monkeypatch.setattr(captured_contracts, "write_file_no_replace", interrupted)
    command = ["verify", *args, *sign, "--receipt", str(receipt), "--html", str(page)]
    result = cli.invoke(app, [*command, "--json"] if json_out else command)
    assert result.exit_code == 1, result.stdout
    assert receipt.is_file() and not page.exists()
    assert "private-" not in result.stdout and str(tmp_path) not in result.stdout
    if json_out:
        status = json.loads(result.stdout)
        assert status["failed_output"] == "receipt" and status["written_outputs"] == []
    else:
        assert (
            "Evidence verified" in result.stdout
            and "Policy regression" in result.stdout
        )
        assert "Owner decision pending" in result.stdout
        assert "Could not confirm receipt" in result.stdout

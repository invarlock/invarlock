"""Escaped Unicode in software submissions and worker results."""

import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from examples.workflow_review.projects.fixture import example
from examples.workflow_review.projects.generate import prepare
from invarlock.cli.app import app
from invarlock.workflows import contracts, projects, protected, software
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_protected_runs import make_rule


def test_function_source_requires_utf8_without_reinterpreting_the_reason():
    source = "def solve(x): return x + 1\n# 📦"
    rule = {
        "kind": "repair",
        "language": "python",
        "starting": source,
        "tests": [[0, 1]],
        "faulty": False,
    }
    fixture = {digest(["python", source]): {"0": 1}}
    for text, result in (
        (json.dumps({"source": "\ud800", "reason": "edit"}), (0, "invalid_submission")),
        (json.dumps({"source": source, "reason": "same"}), (1, "passed")),
        (json.dumps({"source": None, "reason": "\udfff"}), (1, "passed")),
    ):
        observed = software.observe(rule, text, "synthetic", fixture)
        assert software.replay(rule, text, "synthetic", observed) == result


@pytest.mark.parametrize("member", ["edits", "probe", "expected"])
def test_project_rejects_unencodable_submissions(member):
    task = "repair" if member == "edits" else "defect"
    rule, answer, _, fixture = example("python", task, True)
    bad = {rule["entry"]: "\udfff"} if task == "repair" else [{"\ud800": 3}]
    text = json.dumps({**answer, member: bad})
    observed = software.observe(rule, text, "synthetic", fixture)
    assert software.replay(rule, text, "synthetic", observed) == (
        0,
        "invalid_submission",
    )
    if member == "expected":
        # A prior unresolved probe never compared the proposed output.
        observed["runs"][2].update(status="invalid", outputs=[])
        assert software.replay(rule, text, "synthetic", observed) == (
            None,
            "unresolved_probe",
        )
    else:
        assert [job["role"] for job in observed["runs"]] == ["before"]


def test_protected_expected_value_checked_only_after_reference_agreement():
    suite = make_rule("defect")
    text = json.dumps(
        {
            "finding": "fault",
            "entry": "part.py",
            "line": 1,
            "cause": "Wrong count",
            "probe": 3,
            "expected": "\ud800",
        }
    )
    jobs = protected.requests(suite, text)
    runs = [
        {**job, "status": "observed", "outputs": digest(values)}
        for job, values in zip(jobs, [[0] * suite["count"], [4], [4], [3]], strict=True)
    ]
    assert protected.replay(suite, text, runs) == (0, "invalid_submission")
    runs[1].update(status="interrupted", outputs=None)
    assert protected.replay(suite, text, runs) == (None, "infrastructure")


@pytest.mark.parametrize("raw", [rb'[{"x":"\ud800"}]', b"\xff", b"[", b"[]"])
def test_unusable_worker_output_is_unavailable(raw):
    invoke = Mock(return_value=("observed", raw))
    assert projects.invoke(invoke, "image", "python", {}, [1]) == ("infrastructure", [])


def test_worker_accepts_valid_unicode_and_keeps_explicit_compiler_failure():
    invoke = Mock(return_value=("observed", rb'["\ud83d\udce6"]'))
    assert projects.invoke(invoke, "image", "python", {}, [1]) == ("observed", ["📦"])
    invoke.return_value = ("invalid", b"")
    assert projects.invoke(invoke, "image", "python", {}, [1]) == ("invalid", [])


def test_invalid_edit_does_not_abort_signed_siblings(tmp_path):
    root = tmp_path / "review"
    path, trust, key = prepare(root, ["python"])
    plan = read(path)
    slot, _, _, variant = list(contracts.cases(plan))[-1]
    replies = read(root / "subject.json")
    replies[slot] = [json.dumps({"edits": {variant["grade"]["entry"]: "\ud800"}})]
    (root / "subject.json").write_bytes(encode(replies))
    plan["subject"]["artifact"] = digest(replies)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(contracts.expectations(plan, read(trust)["signer"])))
    cli = CliRunner()
    evaluated = cli.invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
            "--json",
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    verified = cli.invoke(
        app,
        [
            "verify",
            str(root / "evidence"),
            "--trust-profile",
            str(trust),
            "--json",
        ],
    )
    assert verified.exit_code == 0, verified.output
    profile = json.loads(verified.stdout)
    assert profile == json.loads(evaluated.stdout)
    assert profile["verified"] and profile["policy_result"] == "regression"
    variants = profile["workflows"][-1]["variants"]
    assert variants[-1]["id"] == slot
    assert variants[-1]["subject"]["status"] == "invalid_submission"
    assert variants[-1]["baseline"]["status"] == "review_required"
    assert variants[0]["subject"]["status"] == "review_required"
    report = cli.invoke(
        app,
        [
            "report",
            str(root / "evidence"),
            "--trust-profile",
            str(trust),
            "--explain",
            "--json",
        ],
    )
    assert report.exit_code == 0, report.output
    result = json.loads(report.stdout)
    detail = result.pop("explanation")["variants"][slot]["subject"]
    assert result == profile and detail["project_repair"]["submission"] == "invalid"

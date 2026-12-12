"""Run the verification failure lab as written, including unexpected errors."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/user-guide/verification-failure-lab.md"


@pytest.fixture
def lab_commands():
    blocks = re.findall(
        r"^```(bash|python)\n(.*?)\n```", GUIDE.read_text(), re.M | re.S
    )
    return [
        code if lang == "bash" else f"python - <<'PY'\n{code}\nPY"
        for lang, code in blocks
    ]


def run_lab(commands, tmp_path):
    # Keep one shell for the documented variables. Use the checkout's CLI even
    # when a different version of the console script is installed.
    script = "\n".join(['invarlock() { python -m invarlock "$@"; }', *commands])
    return subprocess.run(
        ["bash", "-eu", "-c", script],
        cwd=ROOT,
        env={
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(ROOT / "src"),
            "TMPDIR": str(tmp_path.resolve()),
            "LANG": "C.UTF-8",
        },
        text=True,
        capture_output=True,
        timeout=90,
    )


def test_failure_lab_commands(lab_commands, tmp_path):
    result = run_lab(lab_commands, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    checks = [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]
    receipts = {v["signed_receipt"]: v for v in checks if v.get("signed_receipt")}
    assert receipts["accepted.receipt.json"]["ok"] is True
    rejected = receipts["policy-rejected.receipt.json"]
    assert rejected["integrity_ok"] is True
    assert rejected["policy_verdict"] == "fail"
    for name in ("wrong-signer.receipt.json", "wrong-runtime.receipt.json"):
        assert receipts[name]["integrity_ok"] is False
        assert receipts[name]["policy_verdict"] is None
    assert receipts["wrong-signer.receipt.json"]["authenticity"] == "mismatch"
    assert receipts["wrong-runtime.receipt.json"]["authenticity"] == "pinned"
    reports = [
        v for v in checks if v["format_version"] == "invarlock/evidence-report-v2"
    ]
    assert len(reports) == 2
    assert all(v["ok"] is False and not v["written_outputs"] for v in reports)


def test_existing_receipt_stops_policy_exercise(lab_commands, tmp_path):
    name = "policy-rejected.receipt.json"
    index = next(i for i, code in enumerate(lab_commands) if name in code)
    result = run_lab(
        [*lab_commands[:index], f"touch {name}", lab_commands[index]], tmp_path
    )
    assert "receipt destination already exists" in result.stdout + result.stderr
    assert result.returncode != 0


def test_wrong_report_error_with_same_exit_code_stops_lab(lab_commands, tmp_path):
    index = next(
        i for i, code in enumerate(lab_commands) if "report extra-file-evidence" in code
    )
    exercise = lab_commands[index].replace(
        "report extra-file-evidence", "report tampered-evidence"
    )
    result = run_lab([*lab_commands[:index], exercise], tmp_path)
    assert result.returncode != 0
    assert "Unexpected rejection reason" in result.stderr

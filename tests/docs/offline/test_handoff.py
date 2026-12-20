"""Check independent verification and the CI status preserved after reporting."""

import json
import shutil
from xml.etree import ElementTree

import pytest

from invarlock.core.scoring import score
from invarlock.evaluation_records.templates import example_project
from tests.core._support_captured_transactions import _request
from tests.docs.offline.commands import ROOT, block, read, run
from tests.judge_measurements.test_langfuse_journeys import comparison_request

KEYS = "docs/user-guide/key-management.md"
CAPTURED = "docs/user-guide/captured-results.md"


def test_overview_reports_repeated_losses_in_a_passing_local_demo(tmp_path):
    run(tmp_path, block("docs/README.md", "invarlock evaluate --init demo"))
    pack = tmp_path / "demo/artifacts/evidence"
    assert read(pack / "manifest.json")["authentication"] == "unsigned_local"
    assert read(pack / "reports/evaluation.report.json")["decision"] == "pass"
    html = (tmp_path / "review.html").read_text(encoding="utf-8")
    assert "case-0" in html and "Unsigned local evidence" in html

    policy = read(pack / "inputs/policy.json")
    metric = next(m for m in policy["metrics"] if m["name"] == "quality")

    def matches(row):
        return score(
            metric["kind"], row["expected"], row["output"], metric["configuration"]
        )

    baseline = read(pack / "records/baseline.json")["records"]
    candidate = read(pack / "records/subject.json")["records"]
    assert len(baseline) == len(candidate) == 80
    losses = {}
    gains = 0
    for before, after in zip(baseline, candidate, strict=True):
        assert before["id"] == after["id"]
        change = matches(after) - matches(before)
        if change < 0:
            losses[after["id"]] = after["output"]
        gains += change > 0
    assert gains == 7 and len(losses) == 3
    assert set(losses.values()) == {losses["case-0"]}


@pytest.mark.parametrize("page", [KEYS, "docs/security/best-practices.md"])
def test_key_creation(tmp_path, page):
    run(tmp_path, block(page, "openssl genpkey"))
    keys = list(tmp_path.glob("*.pem"))
    assert len(keys) == 2
    assert all(key.stat().st_mode & 0o077 == 0 for key in keys)
    assert keys[0].read_bytes() != keys[1].read_bytes()


@pytest.mark.parametrize("use_environment", [False, True])
def test_native_handoff(tmp_path, use_environment):
    source = ROOT / "examples"
    for name in ("import", "policy", "inputs"):
        shutil.copytree(source / name, tmp_path / name)
    for name in ("request.yaml", "generate_keys.py"):
        shutil.copyfile(source / name, tmp_path / name)
    run(tmp_path, block(KEYS, "generate_keys.py --output-dir"))
    keys = tmp_path / ".keys"
    signer = (keys / "evidence-signer.fingerprint").read_text().strip()
    anchors = read(source / "trusted-inputs/input-digests.json")
    if use_environment:
        run(tmp_path, block(KEYS, "export INVARLOCK_SIGNING_KEY="))
        command = block(KEYS, "--expected-baseline-artifact")
    else:
        run(tmp_path, block(KEYS, "invarlock evaluate request.yaml --signing-key"))
        command = block(
            "docs/user-guide/evidence-and-verification.md",
            "--expected-baseline-artifact",
        )
    run(
        tmp_path,
        command,
        EVIDENCE_SIGNER_FINGERPRINT=signer,
        BASELINE_ARTIFACT=anchors["baseline_artifact"],
        SUBJECT_ARTIFACT=anchors["subject_artifact"],
        SCHEDULE=anchors["canonical_schedule"],
        BASELINE_RUNTIME="sha256:" + "1" * 64,
        SUBJECT_RUNTIME="sha256:" + "2" * 64,
    )
    receipt = read(tmp_path / "verification.receipt.json")
    verdict = receipt["statement"]["verdict"]
    assert verdict["integrity_ok"] is True
    assert verdict["policy_verdict"] == "pass"
    assert verdict["verification_status"] == 0
    release = tmp_path / "release-check/evidence/release-001"
    shutil.copytree(tmp_path / "artifacts/evidence", release)
    run(
        tmp_path,
        block(
            "docs/user-guide/getting-started.md",
            "invarlock report release-check/evidence/",
        ),
    )
    assert (tmp_path / "release-check/evidence.html").stat().st_size > 0


@pytest.mark.parametrize(
    ("page", "key", "profile"),
    [
        (CAPTURED, "evidence-signer.pem", "trust/trust-inputs.json"),
        ("docs/reference/reports.md", "signing-key.pem", "recipient/trust-inputs.json"),
        ("examples/integrations/langfuse/README.md", "signer.pem", "recipient.json"),
    ],
)
def test_captured_handoff(tmp_path, page, key, profile):
    # Replay the 400 retained answers offline. This prepares the verifier pins
    # from reviewed inputs before any evidence is published.
    _, signer, profile_path, _ = comparison_request(tmp_path, "exact_match")
    destination = tmp_path / profile
    directory = destination.parent
    directory.mkdir(exist_ok=True)
    trust = read(profile_path)
    if directory != tmp_path:
        template = json.loads(block(CAPTURED, "invarlock/trust-inputs-v2", "json"))
        assert set(template["anchors"]) == set(trust["anchors"])
        template["anchors"] = trust["anchors"]
        trust = template
        for name in ("policy.json", "verifier.pem"):
            shutil.copy(tmp_path / name, directory / name)
    destination.write_text(json.dumps(trust))
    if signer.name != key:
        signer.rename(tmp_path / key)

    output = run(tmp_path, block(page, f"--trust-profile {profile}"))
    verdict = read(tmp_path / "verification.receipt.json")["statement"]["verdict"]
    assert verdict["integrity_ok"] and verdict["decision"] == "pass"
    if page == CAPTURED:
        evaluation, verification, report = [
            json.loads(line) for line in output.splitlines() if line.startswith("{")
        ]
        assert evaluation["decision"] == "pass"
        assert verification["ok"] and verification["integrity_ok"]
        assert set(report["written_outputs"]) == {"html", "markdown", "junit"}
        for name in report["written_outputs"].values():
            assert (tmp_path / name).stat().st_size > 0
        ElementTree.parse(tmp_path / "results.xml")
    elif page == "docs/reference/reports.md":
        assert "pass" in output.lower()
    else:
        assert (tmp_path / "report.html").stat().st_size > 0


@pytest.mark.parametrize("expected", [0, 7])
def test_reporting_preserves_captured_exit_status(tmp_path, expected):
    baseline, subject, policy = example_project("classification")
    if expected:
        for record in subject["records"]:
            record["output"] = "incorrect"
    _request(tmp_path, baseline, subject, policy)
    run(tmp_path, block(CAPTURED, "evaluation_status=0", "sh"), status=expected)
    report = ElementTree.parse(tmp_path / "results.xml")
    assert bool(report.findall(".//failure")) == (expected == 7)

"""Run the frozen judge tutorials without an SDK, credentials or a live judge."""

import json
import runpy
from xml.etree import ElementTree

import pytest

from tests.core._support_captured_transactions import _private_key
from tests.docs.offline.commands import ROOT, block, read, run, stage

FIXTURE = "examples/judge-measurements"
GUIDE = f"{FIXTURE}/README.md"
REFERENCE = "docs/reference/judge-measurements.md"


@pytest.fixture
def judge(tmp_path):
    stage(tmp_path, FIXTURE)
    run(tmp_path, block(GUIDE, "mkdir judge-demo"))
    return tmp_path / "judge-demo"


@pytest.mark.parametrize(
    ("page", "marker", "report"),
    [
        (GUIDE, "invarlock evaluate request.yaml --unsigned --json", "report.html"),
        (GUIDE, "python import_inspect.py", "report-inspect.html"),
        (f"{FIXTURE}/collection.md", "python import_inspect.py", "report-inspect.html"),
    ],
)
def test_offline_judge_import(judge, page, marker, report):
    out = run(judge, block(page, marker))
    *earlier, evaluation, rendering = [
        json.loads(line) for line in out.splitlines() if line.startswith("{")
    ]
    if earlier:
        assert earlier[0]["format_version"] == "invarlock/judge-evaluation-preflight-v1"
        assert earlier[0]["ok"]
    assert evaluation["authentication"] == "unsigned_local"
    assert evaluation["ok"] and evaluation["decision"] == "insufficient_evidence"
    assert rendering["ok"] and rendering["written_outputs"]["html"] == report
    assert (judge / report).stat().st_size > 0
    if report == "report.html":
        assert (judge / "report.md").stat().st_size > 0
        ElementTree.parse(judge / "report.xml")


def test_judge_policy_exit(judge):
    out = run(judge, block(REFERENCE, "--unsigned --fail-on-policy"), status=7)
    preflight, evaluation = map(json.loads, out.splitlines())
    assert preflight["ok"]
    assert evaluation["ok"] and evaluation["decision"] == "insufficient_evidence"


@pytest.mark.parametrize("page", [GUIDE, REFERENCE])
def test_verified_judge_receipt_can_be_inconclusive(judge, page):
    _, signer = _private_key(judge, "signer-private.pem")
    _private_key(judge, "verifier-private.pem")
    fixture = runpy.run_path(str(ROOT / FIXTURE / "wheel_smoke.py"))
    policy = fixture["recipient_policy"](judge, signer)
    (judge / "recipient-policy.json").write_text(json.dumps(policy))
    publication = json.loads(run(judge, block(GUIDE, "--output signed-evidence")))
    assert publication["authentication"] == "signed"
    command = block(page, "--verifier-identity release-verifier")
    if page == GUIDE:
        receipt = "verification.receipt.json"
    else:
        (judge / "signed-evidence").rename(judge / "evidence")
        command, report = command.split("\ninvarlock report ")
        receipt = "receipt.json"
    verification = json.loads(run(judge, command, status=7))
    assert (
        verification["verified"]
        and verification["authenticated"]
        and verification["replayed"]
    )
    assert not verification["accepted"]
    assert verification["decision"] == "insufficient_evidence"
    statement = read(judge / receipt)["statement"]
    assert statement["result"]["bindings"] == policy["bindings"]
    assert not statement["result"]["accepted"]
    if page == REFERENCE:
        rendered = json.loads(run(judge, "invarlock report " + report))
        assert rendered["ok"] and set(rendered["written_outputs"]) == {
            "html",
            "markdown",
            "junit",
        }


def test_endpoint_setup_stops_before_collection(tmp_path):
    page = "examples/openai-compatible-judge/README.md"
    stage(tmp_path, "examples/openai-compatible-judge", "examples/native-local-judge")
    run(tmp_path, block(page, "mkdir endpoint-judge-work"))
    # Only select preflight from the mixed example. Never enable HTTP collection.
    snippet = block(page, "cd endpoint-judge-work")
    (preflight,) = [
        line
        for line in snippet.splitlines()
        if line.startswith("invarlock evaluate ") and "--preflight" in line.split()
    ]
    work = tmp_path / "endpoint-judge-work"
    result = json.loads(run(work, preflight))
    assert result["ok"] and result["budget_capacity"]["planned_calls"] == 2
    assert not (work / "evidence").exists()

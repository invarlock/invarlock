"""Freeze earlier decisions while hardening newly approved plans."""

import json
from fractions import Fraction

import pytest
from typer.testing import CliRunner

from examples.workflow_review import qualify
from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import expectations, ratings, verify
from invarlock.workflows.contracts import digest, encode, read, validate
from invarlock.workflows.evidence import verify_records
from invarlock.workflows.schedule_comparison import _outcome
from tests.workflows.test_session_boundaries import approve, run

OLD = "invarlock/workflow-plan-v1"
NEW = "invarlock/workflow-plan-v2"
SLOT = "intake/t0-case0/v0"


def test_new_approvals_default_to_v2(tmp_path):
    path, _, _ = generate(tmp_path, selection=["analysis"])
    assert read(path)["format"] == NEW


@pytest.mark.parametrize(
    "version,critical,side,expected",
    [
        (OLD, True, "subject", "pass"),
        (NEW, True, "subject", "insufficient_evidence"),
        (NEW, False, "subject", "pass"),
        (NEW, True, "baseline", "pass"),
    ],
)
def test_descriptive_critical_grade(tmp_path, version, critical, side, expected):
    path, trust, key = generate(tmp_path, selection=["intake", "analysis"], variants=1)
    plan = read(path)
    plan["format"] = version
    w = plan["workflows"][0]
    w["scenarios"][0]["critical"] = critical
    w["policy"]["role"] = "descriptive"
    script = tmp_path / f"{side}.json"
    answers = read(script)
    answers[SLOT] = [None]
    script.write_bytes(encode(answers))
    plan[side]["artifact"] = digest(answers)
    approve(path, trust, plan)
    cli = CliRunner()
    pack = tmp_path / "evidence"
    result = cli.invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
            "--fail-on-policy",
            "--json",
        ],
    )
    assert result.exit_code == (0 if expected == "pass" else 7), result.output
    assert json.loads(result.stdout)["policy_result"] == expected
    html = tmp_path / "review.html"
    for cmd, extra in (("verify", []), ("report", ["--html", str(html)])):
        result = cli.invoke(
            app, [cmd, str(pack), "--trust-profile", str(trust), "--json", *extra]
        )
        assert result.exit_code == 0, result.output
        review = json.loads(result.stdout)
        assert review["verified"] and review["policy_result"] == expected
        workflow = review["workflows"][0]
        assert workflow["unresolved"] == [SLOT] and not workflow["critical_failures"]
        pending = critical and side == "subject"
        if version == NEW:
            assert workflow["pending_critical"] == ([SLOT] if pending else [])
        else:
            assert "pending_critical" not in workflow
    assert ("pending critical grade" in html.read_text()) is pending
    terminal = cli.invoke(app, ["report", str(pack), "--trust-profile", str(trust)])
    assert terminal.exit_code == 0
    assert ("pending critical grade" in terminal.stdout) is pending
    plan["format"] = NEW if version == OLD else OLD
    approve(path, trust, plan)
    other = cli.invoke(
        app, ["verify", str(pack), "--trust-profile", str(trust), "--json"]
    )
    assert other.exit_code == 4 and not json.loads(other.stdout)["verified"]


@pytest.mark.parametrize(
    "literal,direction,exact",
    [
        ("1.0000000000000001", "higher", None),
        ("0.99999999999999999", "higher", Fraction(99999999999999999, 10**17)),
        ("-1e-324", "lower", None),
        ("1e-324", "lower", Fraction(1, 10**324)),
    ],
)
@pytest.mark.parametrize("version", [OLD, NEW])
def test_endpoint_ratings_replay(tmp_path, version, literal, direction, exact):
    path, trust, key = generate(tmp_path, selection=["writing"], variants=1)
    plan = read(path)
    plan["format"] = version
    w = plan["workflows"][0]
    w["direction"] = direction
    job = tmp_path / "judge.json"
    script = read(job)
    best = int(direction == "higher")
    for name in script:
        script[name] = [
            '{"rating":' + (literal if "/subject/" in name else str(best)) + "}"
        ]
    job.write_bytes(encode(script))
    plan["judge"]["artifact"] = digest(script)
    approve(path, trust, plan)
    pack = tmp_path / "evidence"
    run(path, trust, key, tmp_path / "work", pack)
    result = verify(pack, trust)
    assert result["format"] == version.replace("plan", "profile")
    wf = result["workflows"][0]
    subject = wf["variants"][0]["subject"]
    if version == OLD:
        assert result["policy_result"] == "pass"
        assert "score_exact" not in subject and "rating_values_exact" not in subject
        return
    assert result["policy_result"] == (
        "insufficient_evidence" if exact is None else "regression"
    )
    assert subject["graded_trials"] == (0 if exact is None else 2)
    expected = str(exact) if exact is not None else None
    assert subject["score_exact"] == expected
    assert subject["rating_values_exact"] == [expected, expected]
    assert wf["counts"]["subject"]["successful"] == 0
    assert wf["variant_results"]["losses"] == int(exact is not None)
    panel = verify_records(pack, trust)
    summary = qualify._summarize(panel)
    row = wf["variants"][0]
    slot = row["id"]
    records = panel[2]
    # Hold the model response fixed. Only the retained trials differ.
    same = records["subject"][slot]
    counts = _outcome(same, same, row["baseline"], subject)
    assert counts["missing_scores"] == int(exact is None)
    assert counts["changed_scores"] == int(exact is not None)
    key = slot + "/subject"
    control = dict(summary, cases={key: summary["cases"][slot + "/baseline"]})
    change = qualify._case_counts(control, summary, key)
    assert change["score_changed"] == (exact is not None)
    assert change["matched_rating_changes"] == 2 * int(exact is not None)
    html = tmp_path / "grade.html"
    output = CliRunner().invoke(
        app,
        [
            "report",
            str(pack),
            "--trust-profile",
            str(trust),
            "--explain",
            "--html",
            str(html),
        ],
    )
    assert output.exit_code == 0
    for display in (output.stdout, html.read_text()):
        assert (str(exact) if exact is not None else "malformed response") in display


@pytest.mark.parametrize(
    "literal",
    ['"1"', "1e-385", "0e385", "0." + "0" * 127, "null", "NaN", "true", '1,"rating":1'],
)
def test_reject_unusable_trial(literal):
    assert ratings.trial_score('{"rating":' + literal + "}", exact=True) is None


def test_rating_number_budget():
    assert ratings.trial_score('{"rating":1.00e+0}', exact=True) == 1
    assert ratings.trial_score(
        '{"rating":0.' + "0" * 120 + "1e-384}", exact=True
    ) == Fraction(1, 10**505)


@pytest.mark.parametrize("name", ["actions", "intake"])
def test_tool_terminal_is_reachable(tmp_path, name):
    path, trust, _ = generate(tmp_path, selection=[name], variants=1)
    plan = read(path)
    signer = read(trust)["signer"]
    v = plan["workflows"][0]["scenarios"][0]["variants"][0]

    def check():
        validate(plan, expectations(plan, signer))

    if name == "actions":
        v["grade"]["answer"] = '{"call":null}'
    else:
        v["grade"]["expected"]["call"] = "result"
        v["initial"] = {"answer": "ok"}
        v["tools"]["read"] = ["answer"]
    plan["format"] = OLD
    check()
    plan["format"] = NEW
    with pytest.raises(ValueError, match="reserved"):
        check()
    if name == "actions":
        v["grade"]["answer"] = '{"nested":{"call":null}}'
    else:
        v["tools"]["read"] = []
    check()


@pytest.mark.parametrize("role", ["reviewer", "adjudicator"])
def test_collection_key_cannot_review(tmp_path, role):
    path, trust, _ = generate(tmp_path, selection=["writing"])
    plan = read(path)
    signer = read(trust)["signer"]
    w = plan["workflows"][0]
    plan["judge"] = None
    w["rating"].update(
        reviewers=[signer if role == "reviewer" else digest(1), digest(2)],
        adjudicator=signer if role == "adjudicator" else digest(3),
    )
    plan["format"] = OLD
    validate(plan, expectations(plan, signer))
    plan["format"] = NEW
    validate(plan, expectations(plan, digest("independent")))
    with pytest.raises(ValueError, match="collector"):
        validate(plan, expectations(plan, signer))
    validate(plan, expectations(plan, digest("independent")))

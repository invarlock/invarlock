"""Replay synthetic external observations with independent recipient expectations."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.criteria import signer
from invarlock.cli.app import app
from invarlock.engine import workflows
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows.contracts import cases, digest, encode, read, signed
from tests.workflows.test_criterion_review import panel
from tests.workflows.test_session_boundaries import approve


def _plan(root):
    path, trust, key, reviewers = panel(root, mixed=True)
    plan = read(path)
    # A repeated model with distinct signing keys is a valid assignment.
    pins = {
        name: digest(name) for name in ("revision", "runtime", "settings", "template")
    }
    plan["machine_panel"] = {
        "format": "invarlock/machine-panel-v1",
        "members": [
            {"signer": who, "model": "synthetic-rater", **pins} for who in reviewers
        ],
    }
    approve(path, trust, plan)
    return path, trust, key, reviewers


def test_panel_requires_own_collector_and_preapproved_identity(tmp_path):
    path, trust, key, reviewers = _plan(tmp_path)
    plan = read(path)
    journal = tmp_path / "journal"
    for reviewer in reviewers:
        alternate = tmp_path / reviewer[7:]
        alternate.write_bytes(encode(workflows.expectations(plan, reviewer)))
        with pytest.raises(ValueError, match="collector"):
            workflows.collect(
                path, alternate, reviewers[reviewer][0], journal, "baseline"
            )
    assert not journal.exists()
    assert workflows.preflight(path, trust)["sessions"] == 4
    plan["machine_panel"]["members"][0]["settings"] = digest("other")
    path.write_bytes(encode(plan))
    with pytest.raises(ValueError, match="inventory mismatch"):
        workflows.collect(path, trust, key, journal, "baseline")
    assert not journal.exists()


def _trial(token, item, label, responses):
    status = "graded" if label in ("pass", "fail") else label
    value = None
    if "criteria" in item and status in ("graded", "abstained"):
        value = {
            "scope": "pass" if label == "pass" else "abstain",
            "grounding": "fail" if label == "fail" else "pass",
        }
    elif status == "graded":
        value = 1 if label == "pass" else 0.125
    response = None
    if status != "infrastructure":
        responses[token] = ["scripted private output", token, label]
        response = digest(responses[token])
    return {"status": status, "decision": value, "response": response}


def _sign(root, plan, reviewers, labels):
    # Reconstruct the exact masked input from the independently fixed fixture.
    # Neither the deployment names nor the repetition belong in the task.
    plan_id = digest(plan)
    responses = {}
    scripts = {s: read(root / f"{s}.json") for s in ("baseline", "subject")}
    for i, member in enumerate(plan["machine_panel"]["members"]):
        who = member["signer"]
        items, trials = {}, {}
        for slot, workflow, _, variant in cases(plan):
            for side, script in scripts.items():
                answer = script[slot][-1]
                if answer is None:
                    continue
                item = {
                    "question": variant["prompt"],
                    "answer": answer,
                    "reference": variant["reference"],
                    "rubric": workflow["rating"]["rubric"],
                }
                if "criteria" in variant:
                    item["criteria"] = variant["criteria"]
                token = digest([plan_id, f"{slot}/{side}/{i}", item])
                items[token] = item
                label = labels[i] if side == "subject" else "pass"
                trials[token] = _trial(token, item, label, responses)
        expected = {
            "format": "invarlock/masked-machine-tasks-v1",
            "reviewer": who,
            "machine": member,
            "items": items,
        }
        task = read(root / f"tasks-{who[7:]}.json")
        assert task == expected
        workflows.machine_ballot(
            task,
            reviewers[who][0],
            trials,
            root / f"ballot-{who[7:]}.json",
            expected_tasks=digest(expected),
            expected_machine=digest(member),
        )
    (root / "responses.json").write_bytes(encode(responses))


def _review(root, labels=("pass", "pass", "pass"), *, missing=False, manual=False):
    path, trust, key, reviewers = _plan(root)
    plan = read(path)
    if missing:
        script = root / "subject.json"
        answers = read(script)
        answers[next(cases(plan))[0]] = [None]
        script.write_bytes(encode(answers))
        plan["subject"]["artifact"] = digest(answers)
    assessor = root / "assessor.pem"
    if manual:
        variant = next(cases(plan))[3]
        variant["grade"] = {
            "kind": "assessment",
            "method": digest("method"),
            "material": digest("material"),
            "assessor": signer(assessor),
        }
    approve(path, trust, plan)
    expected = workflows.preflight(path, trust)
    assert expected["trials"] == 12 and expected["storage_warning"] is None
    journal = root / "journal"
    for side in ("baseline", "subject"):
        workflows.collect(path, trust, key, journal, side)
    if manual:
        for request in workflows.assessment_requests(path, trust, journal):
            route = "manual" if request["side"] == "subject" else "passed"
            workflows.attest(request, assessor, route, {}, root)
    workflows.collect(path, trust, key, journal, "checks")
    assert workflows.collect(path, trust, key, journal, "mask")["assignments"] == 3
    _sign(root, plan, reviewers, labels)
    sizes = [p.stat().st_size for p in root.glob("tasks-*.json")]
    assert sum(sizes) <= expected["masked_tasks"]["projected_bytes"]
    assert max(sizes) <= expected["masked_tasks"]["largest_file_bytes"]
    stage = workflows.collect(path, trust, key, journal, "judge")
    assert stage["records"] == 12 and stage["complete"]
    assert stage["journal_bytes"] <= expected["projected_journal_bytes"]
    return path, trust, key, reviewers


@pytest.mark.parametrize(
    "second,reserve,policy",
    [
        ("pass", "fail", "pass"),
        ("fail", "pass", "pass"),
        ("fail", "fail", "regression"),
        ("fail", "abstained", "insufficient_evidence"),
        ("malformed", "pass", "insufficient_evidence"),
        ("infrastructure", "pass", "insufficient_evidence"),
        ("abstained", "pass", "insufficient_evidence"),
    ],
)
def test_machine_replay_policy(tmp_path, second, reserve, policy):
    labels = ("pass", second, reserve)
    path, trust, key, _ = _review(tmp_path, labels)
    cli = CliRunner()
    result = cli.invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
            "--workflow-stage",
            "publish",
            "--fail-on-policy",
            "--json",
        ],
    )
    assert result.exit_code == (0 if policy == "pass" else 7), result.stdout
    pack = tmp_path / "evidence"
    profile, plan, records = workflows.verify_records(pack, trust)
    assert json.loads(result.stdout) == profile
    assert profile["verified"] and profile["owner_decision"] is None
    assert profile["machine_panel"] == plan["machine_panel"]
    assert (
        profile["bytes"]
        <= workflows.storage_requirements(path, trust)["projected_bytes"]
    )
    assert profile["providers"]["judge"] == {"runner": "invarlock/machine-panel-v1"}
    assert profile["policy_result"] == policy and profile["billed_cost"] is None
    report = workflows.render_report(pack, trust, explain=True)
    explanation = report.pop("explanation")
    assert report == profile
    for w in profile["workflows"]:
        pair = w["variants"][0]
        slot, subject = pair["id"], pair["subject"]
        trials = [records["judge"][f"{slot}/subject/{i}"] for i in range(3)]
        statuses = ["graded" if s in ("pass", "fail") else s for s in labels]
        assert subject["machine_statuses"] == statuses
        assert [r["machine_status"] for r in trials] == statuses
        assert (trials[1]["response"] is None) == (second == "infrastructure")
        assert subject["trial_infrastructure_failures"] == int(
            second == "infrastructure"
        )
        assert subject["graded_trials"] == statuses.count("graded")
        assert subject["judge_usage"] == dict.fromkeys(
            ("input_tokens", "output_tokens", "elapsed_ms")
        )
        counts = w["counts"]["subject"]
        for k in ("judge_input_tokens", "judge_output_tokens", "judge_latency_ms"):
            assert counts[k] is None
        ratings = explanation["variants"][slot]["subject"]["ratings"]
        assert ratings["source"] == "machine_ballots"
        assert ratings["adjudication"] == (
            "consulted" if second == "fail" else "unused"
        )
        coverage = explanation["reviewer_coverage"][w["id"]]["subject"]
        assert coverage["primary_infrastructure"] == int(second == "infrastructure")
        assert coverage["primary_malformed"] == int(second == "malformed")
        assert coverage["primary_abstentions"] == int(second == "abstained")
        assert w["policy_result"] == policy and pair["baseline"]["score"] == 1
        if policy == "insufficient_evidence":
            assert subject["score"] is None and w["unresolved"] == [slot]
            assert w["pending_critical"] == [slot] and not w["coverage_met"]
        elif policy == "regression":
            assert w["critical_regressions"] == [slot]
            assert subject["score_exact"] == ("0" if w["id"] == "synthesis" else "1/8")
        else:
            assert subject["score_exact"] == "1" and w["coverage_met"]
        if second == "abstained" and w["id"] == "synthesis":
            assert trials[1]["marks"] == ["pass", "abstain"]


@pytest.mark.parametrize("manual", [True, False])
def test_no_machine_grade_for_referral_or_absent_answer(tmp_path, manual):
    path, trust, key, _ = _review(tmp_path, missing=not manual, manual=manual)
    pack = tmp_path / "evidence"
    original = workflows.publish(path, trust, key, tmp_path / "journal", pack)
    result, _, records = workflows.verify_records(pack, trust)
    assert result == original and result["policy_result"] == "insufficient_evidence"
    pair = result["workflows"][0]["variants"][0]
    side = pair["subject"]
    assert side["mechanical"] is None and side["score"] is None
    if manual:
        assert side["status"] == "manual" and side["graded_trials"] == 3
    else:
        assert side["machine_statuses"] == ["missing_answer"] * 3
        assert side["trial_attempts"] == side["trial_infrastructure_failures"] == 0
        for i in range(3):
            trial = records["judge"][f"{pair['id']}/subject/{i}"]
            assert trial["stop"] == "missing_answer" and trial["answer"] is None
            assert "machine_status" not in trial and "response" not in trial


def test_independent_machine_receipt_and_cpu_report(tmp_path):
    source = tmp_path / "collector"
    path, trust, key, reviewers = _review(source)
    recipient = tmp_path / "recipient"
    pack = recipient / "review"
    profile = workflows.publish(path, trust, key, source / "journal", pack)
    assert all(b"scripted private output" not in p.read_bytes() for p in pack.iterdir())
    approved = recipient / "expected.json"
    approved.write_bytes(trust.read_bytes())
    verifier = recipient / "verifier.pem"
    fingerprint = signer(verifier)
    receipt = recipient / "receipt.json"
    cli = CliRunner()
    args = [str(pack), "--trust-profile", str(approved), "--json"]
    result = cli.invoke(
        app,
        [
            "verify",
            *args,
            "--receipt",
            str(receipt),
            "--verifier-identity",
            "recipient",
            "--verifier-signing-key",
            str(verifier),
        ],
    )
    assert result.exit_code == 0 and json.loads(result.stdout) == profile
    assert (
        workflows.verify_receipt(pack, approved, receipt, fingerprint, "recipient")
        == profile
    )
    html = recipient / "review.html"
    result = cli.invoke(app, ["report", *args, "--html", str(html)])
    assert result.exit_code == 0 and "External machine ratings" in html.read_text()
    assert json.loads(result.stdout) == profile
    for who, (private, sk) in reviewers.items():
        bad = recipient / (who[7:] + ".json")
        with pytest.raises(ValueError, match="separate verifier"):
            workflows.verify(
                pack,
                approved,
                receipt=bad,
                verifier_signing_key=private,
                verifier_identity="recipient",
            )
        assert not bad.exists()
        # Reject a correctly signed receipt from a panel key on import, too.
        bad.write_bytes(encode(signed(read(receipt)["body"], sk)))
        with pytest.raises(ValueError, match="receipt mismatch"):
            workflows.verify_receipt(pack, approved, bad, who, "recipient")


@pytest.mark.parametrize("change", ["extra", "response", "runner"])
def test_signed_inconsistent_machine_evidence(tmp_path, change):
    path, trust, key, reviewers = _review(tmp_path)
    pack = tmp_path / "pack"
    workflows.publish(path, trust, key, tmp_path / "journal", pack)
    page = pack / ("judge-000000.json" if change == "runner" else "ballots.json")
    body = read(page)["body"]
    if change == "runner":
        body["receipt"] = {"runner": "human"}
    else:
        # All primary grades agree. Even the unused reserve must match exactly.
        who = list(reviewers)[-1]
        ballot = body["ballots"][who]["body"]
        trials = ballot["trials"]
        trial = next(iter(trials.values()))
        if change == "extra":
            trials[digest("unplanned")] = trial
        else:
            trial["response"] = digest("different response")
        body["ballots"][who] = signed(ballot, reviewers[who][1])
    # Refresh both collector signatures and the byte inventory so replay
    # must catch the discrepancy even though the reported scores are equal.
    collector = _load_private_key(key)
    document = signed(body, collector)
    page.write_bytes(encode(document))
    manifest = pack / "workflow.json"
    index = read(manifest)["body"]
    entry = next(s for s in index["shards"] if s["name"] == page.name)
    entry.update(sha256=digest(document), bytes=page.stat().st_size)
    manifest.write_bytes(encode(signed(index, collector)))
    result = CliRunner().invoke(
        app, ["verify", str(pack), "--trust-profile", str(trust), "--json"]
    )
    assert result.exit_code == 4
    invalid = json.loads(result.stdout)
    assert invalid["verified"] is False and "policy_result" not in invalid
    assert {
        "extra": "exact masked assignment",
        "response": "reviewer record mismatch",
        "runner": "runner mismatch",
    }[change] in invalid["error"]


@pytest.mark.parametrize("second,mark", [("fail", "fail"), ("infrastructure", None)])
def test_unavailable_marks_keep_reviewer_positions(tmp_path, second, mark):
    path, trust, key, _ = _review(tmp_path, ("malformed", second, "pass"))
    pack = tmp_path / "review"
    workflows.publish(path, trust, key, tmp_path / "journal", pack)
    html = tmp_path / "review.html"
    report = workflows.render_report(pack, trust, explain=True, html=html)
    subject = report["workflows"][0]["variants"][0]["subject"]
    assert subject["score"] is None
    assert subject["criterion_review"]["grounding"] == {
        "primary": [None, mark],
        "disagreement": False,
        "adjudicator": "pass",
    }
    assert f"grounding (unavailable, {mark or 'unavailable'}" in html.read_text()

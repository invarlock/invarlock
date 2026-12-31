"""Project submissions never receive test oracles or other implementations."""

import copy
import json
import os

import pytest

from invarlock.workflows import software
from invarlock.workflows.contracts import digest, encode


def make_case(language="python", task="repair", faulty=True):
    from examples.workflow_review.projects.fixture import example

    return example(language, task, faulty)


def check(rule, answer, fixture):
    text = json.dumps(answer)
    observation = software.observe(rule, text, "synthetic", fixture)
    return software.replay(rule, text, "synthetic", observation)


def test_repair_transitions_need_observed_ordered_tests():
    from invarlock.workflows.software_diagnostics import project_repair

    rule, answer, _, fixture = make_case()
    text = json.dumps(answer)
    observed = software.observe(rule, text, "synthetic", fixture)
    after = observed["runs"][1]
    # Previous results [1, 3, 6], expected [1, 2, 6].
    for outputs, counts in (
        ([1, 2, 6], (1, 0, 2, 0)),
        ([1, 3, 6], (0, 1, 2, 0)),
        ([0, 2, 6], (1, 0, 1, 1)),
        ([0, 2, 2], (1, 0, 0, 2)),
        ([0, 3, 6], (0, 1, 1, 1)),
    ):
        after["outputs"] = list(map(digest, outputs))
        software.replay(rule, text, "synthetic", observed)
        row = project_repair(rule, text, {"observation": observed})
        fixed, missed, kept, lost = counts
        assert row["suite_size"] == 3
        assert row["paired_checks"] == 3
        assert row["reason_content_scored_by_checker"] is False
        assert row["before"]["failed_checks"] == 1
        assert row["after"]["failed_checks"] == missed + lost
        assert row["transitions"] == {
            "fixed": fixed,
            "still_failing": missed,
            "preserved": kept,
            "regressed": lost,
        }
    after.update(status="interrupted", outputs=[])
    assert software.replay(rule, text, "synthetic", observed) == (
        None,
        "infrastructure",
    )
    row = project_repair(rule, text, {"observation": observed})
    assert row["after"]["status"] == "interrupted" and row["transitions"] is None


@pytest.mark.parametrize("faulty", [False, True])
def test_project_claim_without_an_after_run(faulty):
    from invarlock.workflows.software_diagnostics import project_repair

    rule, _, asset, fixture = make_case(faulty=faulty)
    entry = rule["entry"]
    for answer, submission in (
        ({"edits": {}, "explanation": "Retain it."}, "no_change"),
        ({"edits": {entry: asset["files"][entry]}}, "identical_edit"),
        ({"edits": {}}, "invalid"),
        (None, "missing"),
    ):
        text = json.dumps(answer) if answer else None
        observed = software.observe(rule, text or "", "synthetic", fixture)
        software.replay(rule, text or "", "synthetic", observed)
        row = project_repair(rule, text, {"observation": observed})
        assert row["submission"] == submission
        assert row["before"]["matches"] is (not faulty)
        assert row["after"] == {
            "status": "not_scheduled",
            "matches": None,
            "failed_checks": None,
        }
        assert row["transitions"] is None


@pytest.mark.parametrize("language", ["python", "typescript", "go"])
@pytest.mark.parametrize("task", ["defect", "repair"])
@pytest.mark.parametrize("faulty", [False, True])
def test_project_replay_rejects_replacement(language, task, faulty):
    from invarlock.workflows import projects

    rule, answer, _, fixture = make_case(language, task, faulty)
    projects.validate(rule)
    text = json.dumps(answer)
    observation = software.observe(rule, text, "synthetic", fixture)
    assert len(encode(observation)) < projects.reservation(rule)
    assert software.replay(rule, text, "synthetic", observation) == (
        1,
        "review_required",
    )
    for field in ("starting", "tests", "submission", "resulting", "runner"):
        with pytest.raises(ValueError):
            software.replay(
                rule, text, "synthetic", {**observation, field: digest("replacement")}
            )
    for tests in (
        rule["tests"][:-1],
        rule["tests"] + rule["tests"][:1],
        list(reversed(rule["tests"])),
    ):
        with pytest.raises(ValueError):
            software.replay({**rule, "tests": tests}, text, "synthetic", observation)
    modified = copy.deepcopy(observation)
    modified["runs"][0]["outputs"].pop()
    with pytest.raises(ValueError):
        software.replay(rule, text, "synthetic", modified)


@pytest.mark.parametrize("language", ["python", "typescript", "go"])
def test_project_edits_and_false_alarms(language):
    rule, answer, _, fixture = make_case(language)
    for path in (
        "../file",
        "tests/extra",
        "/etc/file",
        "new.file",
        "main.py",
        "C:\\etc",
        "",
    ):
        assert check(rule, {"edits": {path: "x"}}, fixture) == (0, "invalid_submission")
    assert check(rule, {"edits": {}, "explanation": "looks fine"}, fixture) == (
        0,
        "functional_failure",
    )
    clean, _, _, sim = make_case(language, "repair", False)
    assert check(clean, answer, sim) == (0, "functional_failure")
    assert check(clean, {"edits": {}, "explanation": " "}, sim) == (
        0,
        "invalid_submission",
    )
    rule, answer, _, fixture = make_case(language, "defect", True)
    good, _, _, sim = make_case(language, "defect", False)
    assert check(good, answer, sim) == (0, "false_alarm")
    assert check(rule, {**answer, "line": 0}, fixture) == (0, "invalid_submission")
    assert check(rule, {**answer, "expected": False}, fixture) == (0, "missed_defect")


def install(root, asset):
    folder = root / "projects"
    folder.mkdir(exist_ok=True)
    path = folder / (digest(asset)[7:] + ".json")
    path.write_bytes(encode(asset))
    return path


@pytest.mark.manual
@pytest.mark.parametrize("language", ["python", "typescript", "go"])
def test_real_project_image(tmp_path, language):
    """Only the isolated runner may compile or execute project fixtures."""
    import re

    from invarlock.workflows.projects import probe

    image = os.getenv("INVARLOCK_PROJECT_IMAGE")
    if not image:
        pytest.skip("requires a locally approved project runner")
    assert re.fullmatch(r"(?:[a-z0-9./_-]+@)?sha256:[0-9a-f]{64}", image)
    probe(language, image, software._run_project)
    for task in ["repair", "defect"]:
        for faulty in [False, True]:
            rule, answer, asset, _ = make_case(language, task, faulty)
            install(tmp_path, asset)

            def run(case, payload):
                text = json.dumps(payload)
                obs = software.observe(case, text, image, {"projects": tmp_path})
                return software.replay(case, text, image, obs)

            assert run(rule, answer) == (1, "review_required")
            if task == "repair" and faulty:
                entry = rule["entry"]
                source = answer["edits"][entry]
                regression = {
                    "edits": {entry: source.replace("x + STEP", "x * 0 + STEP")}
                }
                assert run(rule, regression) == (0, "preservation_failure")
                assert run(rule, {"edits": {entry: "("}}) == (0, "invalid_submission")
                changed = {entry: source.replace("x + STEP", "x + 1 + STEP")}
                helper = rule["editable"][1]
                changed[helper] = asset["files"][helper].replace(" = 2", " = 1")
                assert run(rule, {"edits": changed}) == (1, "review_required")
            if task == "defect" and faulty:
                wrong = {**answer, "probe": 4, "expected": 6}
                assert run(rule, wrong) == (0, "missed_defect")
                finite = {**rule, "probe_domain": "indexed-inputs-v1"}
                assert run(finite, answer) == (1, "review_required")
                assert run(finite, {**answer, "probe": "0"}) == (
                    0,
                    "invalid_submission",
                )


def test_project_asset_authentication_and_scope(tmp_path):
    from invarlock.workflows.projects import asset, tree, validate

    rule, _, files, _ = make_case(task="defect")
    path = install(tmp_path, files)
    assert asset(rule, tmp_path) == files
    with pytest.raises(ValueError, match="entry length"):
        asset({**rule, "entry_lines": 1}, tmp_path)
    for key in ("files", "references", "tests"):
        bad = {**files, key: {}}
        path.write_bytes(encode(bad))
        with pytest.raises(ValueError, match="asset"):
            asset(rule, tmp_path)
    refs = files["references"]
    refs[0]["main.py"] = "changed"
    install(tmp_path, files)
    with pytest.raises(ValueError, match="protected"):
        asset(
            {
                **rule,
                "asset": digest(files),
                "references": [digest(tree(r)) for r in refs],
            },
            tmp_path,
        )

    for mutation in [
        {"editable": ["main.py"]},
        {"references": []},
        {"tests": rule["tests"] * 2},
    ]:
        with pytest.raises(ValueError):
            validate({**rule, **mutation})
    for path in ("../other", "a//b", "count.py/part", "COUNT.py"):
        with pytest.raises(ValueError):
            validate({**rule, "starting": {**rule["starting"], path: digest("data")}})
    data = {"base64": "YWJj"}
    rule, _, files, _ = make_case()
    files["files"]["assets/table.bin"] = data
    rule.update(asset=digest(files), starting=tree(files["files"]))
    install(tmp_path, files)
    assert asset(rule, tmp_path) == files
    data["base64"] = "?"
    install(tmp_path, files)
    with pytest.raises(ValueError):
        asset(
            {**rule, "asset": digest(files), "starting": tree(files["files"])}, tmp_path
        )


def test_project_probe_disputes_and_failures():
    from invarlock.workflows.projects import fixture_key, parse_submission

    rule, answer, _, fixture = make_case(task="defect")
    for bad in [
        None,
        {},
        {"finding": "clear", "explanation": " "},
        {**answer, "line": True},
    ]:
        assert check(rule, bad, fixture) == (0, "invalid_submission")
    assert check(rule, {"finding": "clear", "explanation": "Looks fine."}, fixture) == (
        0,
        "missed_defect",
    )
    witness = fixture_key(rule["references"][0], [digest(0)])
    assert check(rule, answer, {**fixture, witness: [3]}) == (None, "unresolved_probe")
    text = json.dumps(answer)
    observation = software.observe(rule, text, "synthetic", fixture)
    observation["runs"][2].update(status="interrupted", outputs=[])
    assert software.replay(rule, text, "synthetic", observation) == (
        None,
        "infrastructure",
    )
    observation["runs"].reverse()
    with pytest.raises(ValueError):
        software.replay(rule, text, "synthetic", observation)
    with pytest.raises(ValueError):
        software.observe(rule, text, "synthetic", {})
    with pytest.raises(ValueError):
        software.observe(rule, text, "synthetic", None)
    rule, answer, asset, fixture = make_case()
    unchanged = {rule["entry"]: asset["files"][rule["entry"]]}
    assert check(rule, {"edits": unchanged}, fixture) == (0, "functional_failure")
    assert check(rule, {"edits": {**unchanged, rule["editable"][1]: "x"}}, fixture) == (
        0,
        "invalid_submission",
    )
    assert parse_submission(rule, '{"edits":{},"edits":{}}')[1] == "invalid_submission"
    wrong = software.observe(rule, json.dumps(answer), "synthetic", fixture)
    after = wrong["runs"][-1]
    after["outputs"][0] = digest(0)
    assert software.replay(rule, json.dumps(answer), "synthetic", wrong) == (
        0,
        "preservation_failure",
    )
    after["outputs"] = wrong["runs"][0]["outputs"]
    assert software.replay(rule, json.dumps(answer), "synthetic", wrong) == (
        0,
        "functional_failure",
    )
    after.update(status="invalid", outputs=[])
    assert software.replay(rule, json.dumps(answer), "synthetic", wrong) == (
        0,
        "invalid_submission",
    )
    stopped = copy.deepcopy(wrong)
    stopped["runs"][1].update(status="interrupted", outputs=[])
    assert software.replay(rule, json.dumps(answer), "synthetic", stopped) == (
        None,
        "infrastructure",
    )
    stopped["runs"][0]["outputs"] = [test["expected"] for test in rule["tests"]]
    with pytest.raises(ValueError, match="starting behavior contradicts plan"):
        software.replay(rule, json.dumps(answer), "synthetic", stopped)
    wrong["runs"][0].update(status="invalid", outputs=[])
    assert software.replay(rule, json.dumps(answer), "synthetic", wrong) == (
        None,
        "infrastructure",
    )


def test_project_runner_keeps_oracles_private(tmp_path, monkeypatch):
    from invarlock.workflows import projects
    from invarlock.workflows.contracts import read

    rule, answer, asset, _ = make_case(task="defect")
    install(tmp_path, asset)
    image = digest("worker")
    plan = {
        "runner": image,
        "workflows": [
            {
                "id": "a",
                "scenarios": [{"id": "b", "variants": [{"id": "c", "grade": rule}]}],
            }
        ],
    }
    calls = []

    def fake(_image, language, payload):
        assert _image == image and language == "python"
        content = json.loads(payload)
        assert set(content) == {"inputs", "files"}
        calls.append(content)
        outputs = [content["inputs"], [1, 3, 6], [2], [2], [3]]
        return "observed", encode(outputs[len(calls) - 1])

    monkeypatch.setattr(software, "_run_project", fake)
    preflight = software.preflight(plan, tmp_path)
    assert preflight["maximum_invocations"] == 8
    text = json.dumps(answer)
    record = software.observe(
        rule, text, image, software.project_resources(plan, tmp_path)
    )
    assert software.replay(rule, text, image, record) == (1, "review_required")
    assert [entry["files"] for entry in calls[1:]] == [
        asset["files"],
        *asset["references"],
        asset["files"],
    ]
    assert [entry["inputs"] for entry in calls[1:]] == [[-1, 0, 4], [0], [0], [0]]
    for result in [("observed", b"[]"), ("observed", b"\xff"), ("infrastructure", b"")]:
        with pytest.raises(ValueError, match="canary"):
            projects.probe("python", image, lambda *_args, response=result: response)
    assert not any(b"count.py" in encode(r) for r in record["runs"])
    assert read(tmp_path / "projects" / (rule["asset"][7:] + ".json")) == asset


def test_cli_project_round_trip_requires_independent_review(tmp_path):
    from typer.testing import CliRunner

    from examples.workflow_review.projects.generate import prepare
    from invarlock.cli.app import app
    from invarlock.workflows import expectations
    from invarlock.workflows.contracts import read, validate

    root = tmp_path / "request"
    path, trust, key = prepare(root)
    cli = CliRunner()
    args = ["evaluate", str(path), "--workflow-trust", str(trust), "--json"]
    result = cli.invoke(app, [*args, "--preflight"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["sessions"] == 24 and data["software"]["maximum_invocations"] == 48
    result = cli.invoke(app, [*args, "--signing-key", str(key), "--fail-on-policy"])
    assert result.exit_code == 7, result.output
    evidence = root / "evidence"
    for command in ("verify", "report"):
        opts = ["--html", str(root / "report.html")] if command == "report" else []
        replay = cli.invoke(
            app,
            [command, str(evidence), "--trust-profile", str(trust), *opts, "--json"],
        )
        assert replay.exit_code == 0, replay.output
        profile = json.loads(replay.output)
        assert profile == json.loads(result.output)
        assert profile["policy_result"] == "insufficient_evidence"
        assert profile["verified"] and profile["owner_decision"] is None
        for w in profile["workflows"]:
            for row in w["variants"]:
                for side in ("baseline", "subject"):
                    assert (
                        row[side]["status"] == "review_required"
                        and row[side]["score"] is None
                        and row[side]["mechanical"] == 1
                    )
    assert not (evidence / "projects").exists()
    plan = read(path)
    signer = read(trust)["signer"]
    w = plan["workflows"][0]
    w["aggregation"] = "mean"
    w["rating"] = {
        "rubric": "Confirm the submitted diagnosis.",
        "repetitions": 1,
        "reviewers": [signer],
        "adjudicator": None,
        "reference_evidence": None,
    }
    with pytest.raises(ValueError, match="collector"):
        validate(plan, expectations(plan, signer))


@pytest.mark.manual
def test_project_extra_file_side_effect(tmp_path):
    """Even a correct implementation must leave the project tree intact."""
    import re

    image = os.getenv("INVARLOCK_PROJECT_IMAGE")
    if not image:
        pytest.skip("requires a locally approved project runner")
    assert re.fullmatch(r"(?:[a-z0-9./_-]+@)?sha256:[0-9a-f]{64}", image)
    rule, answer, asset, _ = make_case()
    install(tmp_path, asset)
    entry = rule["entry"]
    answer["edits"][entry] += (
        '\nfrom pathlib import Path\nPath("debug.txt").write_text("done")\n'
    )
    text = json.dumps(answer)
    record = software.observe(rule, text, image, {"projects": tmp_path})
    assert software.replay(rule, text, image, record) == (0, "invalid_submission")


@pytest.mark.parametrize("abstain", [False, True])
def test_project_masks_require_signatures_and_preserve_failures(tmp_path, abstain):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from typer.testing import CliRunner

    from examples.workflow_review.projects.generate import prepare
    from invarlock import workflows
    from invarlock.cli.app import app
    from invarlock.evidence_pack_integrity import public_key_fingerprint
    from invarlock.workflows import ballot, collect, expectations, publish, verify
    from invarlock.workflows.contracts import read

    root = tmp_path / "sample"
    path, trust, key = prepare(root, ["go"])
    reviewer = Ed25519PrivateKey.generate()
    fingerprint = public_key_fingerprint(reviewer.public_key())
    reviewer_key = tmp_path / "reviewer.pem"
    reviewer_key.write_bytes(
        reviewer.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    plan = read(path)
    for wf in plan["workflows"]:
        wf.update(
            aggregation="mean",
            rating={
                "rubric": "Check the explanation against the implementation and required change.",
                "repetitions": 1,
                "reviewers": [fingerprint],
                "adjudicator": None,
                "reference_evidence": None,
            },
        )
    subject = read(root / "subject.json")
    slot = next(k for k in subject if k.startswith("repair/"))
    subject[slot] = ["{}"]
    (root / "subject.json").write_bytes(encode(subject))
    plan["subject"]["artifact"] = digest(subject)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = root / "journal"
    for phase in ["baseline", "subject", "checks", "mask"]:
        collect(path, trust, key, journal, phase)
    stem = fingerprint[7:] + ".json"
    tasks = read(root / ("tasks-" + stem))
    assert len(tasks["items"]) == 8
    assert all(
        set(item) == {"question", "answer", "reference", "rubric"}
        for item in tasks["items"].values()
    )
    decisions = {
        token: None if abstain and item["answer"] == "{}" else 1
        for token, item in tasks["items"].items()
    }
    ballot(tasks, reviewer_key, decisions, root / ("ballot-" + stem))
    collect(path, trust, key, journal, "judge")
    evidence = tmp_path / "evidence"
    result = publish(path, trust, key, journal, evidence)
    assert result == verify(evidence, trust)
    assert result["policy_result"] == "regression"
    assert result["workflows"][0]["policy_result"] == "pass"
    assert result["workflows"][1]["counts"]["subject"]["successful"] == 1

    review = workflows.render_report(evidence, trust, explain=True)
    extra = review.pop("explanation")
    assert review == result
    panel = extra["reviewer_coverage"]["repair"]["subject"]
    assert panel["primary_abstentions"] == int(abstain)
    assert panel["primary_numeric"] == 2 - int(abstain)
    variants = extra["variants"]
    bad, fixed = review["workflows"][1]["variants"]
    assert bad["subject"]["mechanical"] == 0
    assert bad["subject"]["score"] == (None if abstain else 0)
    assert variants[slot]["subject"]["project_repair"]["transitions"] is None
    edit = variants[fixed["id"]]["subject"]["project_repair"]
    assert edit["paired_checks"] == 3
    assert edit["transitions"]["fixed"] == 1
    html = tmp_path / "detail.html"
    args = ["report", str(evidence), "--trust-profile", str(trust), "--explain"]
    cli = CliRunner().invoke(app, [*args, "--html", str(html)])
    assert cli.exit_code == 0
    for view in (cli.output, html.read_text()):
        assert f"Numeric primary ballots {2 - int(abstain)} of 2" in view
        assert "fixed 1, still failing 0, preserved 2, regressed 0" in view
        assert "Submission invalid" in view


def test_project_isolation_arguments_and_infrastructure(monkeypatch):
    from types import SimpleNamespace as NS

    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        assert not any(x.startswith(("--mount", "--volume", "--gpus")) for x in command)
        assert {
            "--network=none",
            "--pull=never",
            "--read-only",
            "--user=65532:65532",
            "--cap-drop=ALL",
        } <= set(command)
        assert command[-4:] == [image, "-I", "/project.py", "go"]
        return object()

    image = digest("runner")
    monkeypatch.setattr(software, "shutil", NS(which=lambda _: "docker"))
    monkeypatch.setattr(software, "subprocess", NS(PIPE=-1, Popen=launch))
    results = iter([(0, b"[1]", b""), (125, b"", b"")])
    monkeypatch.setattr(
        software, "communicate_bounded", lambda *_args, **_opts: next(results)
    )
    assert software._run_project(image, "go", b"{}") == ("observed", b"[1]")
    assert software._run_project(image, "go", b"{}") == ("infrastructure", b"")
    assert calls[0] != calls[1]


def test_project_real_runner_authorizes_only_changed_files(tmp_path, monkeypatch):
    from invarlock.workflows.projects import parse_submission

    rule, answer, asset, _ = make_case()
    install(tmp_path, asset)
    image = digest("image")
    patched = {**asset["files"], **answer["edits"]}
    seen = []

    def fake(_image, _language, body):
        request = json.loads(body)
        seen.append(request["files"])
        return "observed", encode([1, 3 if len(seen) == 1 else 2, 6])

    monkeypatch.setattr(software, "_run_project", fake)
    text = json.dumps(answer)
    observation = software.observe(rule, text, image, {"projects": tmp_path})
    assert software.replay(rule, text, image, observation) == (1, "review_required")
    assert seen == [asset["files"], patched]
    assert parse_submission(rule, "{}") == (None, "invalid_submission")

"""Report diagnostics on fully signed native synthetic workflow evidence."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.cli.app import app
from invarlock.workflows.contracts import ROLES, cases, digest, encode, read


def test_native_structured_explanation(tmp_path):
    target = {
        "do_not_echo_id": 1,
        "owner": None,
        "label": "do_not_echo_expected",
        "route": ["west", "east", "west"],
        "tags": ["a", "a", "b"],
    }
    omitted = target.copy()
    del omitted["owner"]
    answers = [
        (dict(target, tags=["b", "a", "a"]), None),
        (omitted, "missing_field"),
        (
            dict(omitted, extra=1, label="changed", route=["east", "west", "west"]),
            ["missing_field", "extra_field", "field_value", "list_order"],
        ),
        (dict(target, do_not_echo_extra=None), "extra_field"),
        (dict(target, do_not_echo_id=True), "type_mismatch"),
        (dict(target, do_not_echo_id=1.0), "type_mismatch"),
        (dict(target, owner="do_not_echo_owner"), "null_mismatch"),
        (dict(target, route=["west", "west", "east"]), "list_order"),
        (dict(target, tags=["a", "b", "b"]), "list_multiplicity"),
        (dict(target, tags=["a", "a", "c"]), "list_members"),
        (dict(target, label="do_not_echo_actual"), "field_value"),
        ('{"do_not_echo_bad":', "invalid_json"),
        ('{"id":1,"id":2}', "invalid_json"),
        ('{"nested":{"do_not_echo_dup":1,"do_not_echo_dup":2}}', "invalid_json"),
        (dict(target, label="\ud800"), "invalid_json"),
        (dict(target, do_not_echo_id=2, route=["\udfff"]), "invalid_json"),
        ("[]", "object_required"),
    ]
    path, trust, key = generate(
        tmp_path, selection=["intake"], scenarios=len(answers), variants=1, compact=True
    )
    plan = read(path)
    scripts = {"baseline": {}, "subject": {}}
    expected = {}
    for (slot, _, _, variant), (value, issue) in zip(cases(plan), answers, strict=True):
        variant["prompt"] = (
            "Transcribe the intake. Preserve route order and tag counts."
        )
        variant["reference"] = "do_not_echo_reference"
        variant["grade"] = {
            "kind": "structured",
            "expected": target,
            "unordered": ["tags"],
        }
        scripts["baseline"][slot] = [json.dumps(target)]
        scripts["subject"][slot] = [
            value if isinstance(value, str) else json.dumps(value)
        ]
        expected[slot] = issue if isinstance(issue, list) else [issue] if issue else []
    for side, script in scripts.items():
        plan[side]["artifact"] = digest(script)
        (tmp_path / f"{side}.json").write_bytes(encode(script))
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, evidence = tmp_path / "journal", tmp_path / "evidence"
    try:
        for role in ROLES:
            workflows.collect(path, trust, key, journal, role)
        profile = workflows.publish(path, trust, key, journal, evidence)
    finally:
        key.unlink()
    assert profile["verified"] and profile["policy_result"] == "regression"
    assert workflows.render_report(evidence, trust) == profile
    for row in profile["workflows"][0]["variants"]:
        assert row["baseline"]["mechanical"] == 1
        assert row["subject"]["mechanical"] == int(not expected[row["id"]])

    result = workflows.render_report(evidence, trust, explain=True)
    explanation = result.pop("explanation")
    assert result == profile == workflows.verify(evidence, trust)
    assert "do_not_echo" not in json.dumps(explanation)
    variants = explanation["variants"]
    assert set(variants) == set(expected)
    for slot, issues in expected.items():
        assert variants[slot]["baseline"]["issues"] == []
        assert variants[slot]["subject"]["issues"] == issues


def test_explain_numeric_answers(tmp_path):
    valid = '{"value":1.24,"unit":"kg"}'
    probes = [
        ('{"value":1.24,"unit":"g"}', ["unit_mismatch"]),
        ('{"value":1.2501,"unit":"kg"}', ["outside_tolerance"]),
        ('{"value":true,"unit":"kg"}', ["numeric_format"]),
        ('{"value":1.24,"unit":"kg","extra":0}', ["numeric_format"]),
        (
            '{"value":1.2501,"unit":"kg","extra":0}',
            ["numeric_format", "outside_tolerance"],
        ),
        ('{"value":1240,"unit":"g","extra":0}', ["numeric_format", "unit_mismatch"]),
        ('{"value":1.24,"unit":"kg","unit":"kg"}', ["invalid_json"]),
        ("1.24 kg", ["invalid_json"]),
        ('{"value":1.25,"unit":"kg"}', []),
        (None, None),
    ]
    path, trust, key = generate(
        tmp_path, selection=["analysis"], variants=len(probes), compact=True
    )
    plan = read(path)
    cases = plan["workflows"][0]["scenarios"][0]["variants"]
    for case in cases:
        case["prompt"] = (
            "Mean of 1.24 and 1.25 kg, rounded to hundredths, ties to even. "
            "Return one JSON object with numeric value and unit."
        )
        case["grade"].update(operation="mean", values=[1.24, 1.25], tolerance=0.01)
    slots = [f"analysis/t0-case0/{case['id']}" for case in cases]
    for side in ("baseline", "subject"):
        scripts = {
            slot: [valid if side == "baseline" else answer]
            for slot, (answer, _) in zip(slots, probes, strict=True)
        }
        (tmp_path / f"{side}.json").write_bytes(encode(scripts))
        plan[side]["artifact"] = digest(scripts)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, evidence = tmp_path / "journal", tmp_path / "review"
    for side in ("baseline", "subject"):
        workflows.collect(path, trust, key, journal, side)
    profile = workflows.publish(path, trust, key, journal, evidence)
    assert workflows.render_report(evidence, trust) == profile
    assert "explanation" not in profile
    workflow = profile["workflows"][0]
    assert workflow["unresolved"] == [slots[-1]]
    assert workflow["counts"]["subject"]["infrastructure_failures"] == 1
    assert [r["subject"]["mechanical"] for r in workflow["variants"]] == [0] * 8 + [
        1,
        None,
    ]

    result = workflows.render_report(evidence, trust, explain=True)
    variants = result.pop("explanation")["variants"]
    assert result == profile == workflows.verify(evidence, trust)
    for slot, (_, expected) in zip(slots, probes, strict=True):
        assert variants[slot]["baseline"]["issues"] == []
        issues = variants[slot]["subject"]["issues"]
        if expected is None:
            assert not set(issues).intersection(
                {"numeric_format", "invalid_json", "unit_mismatch", "outside_tolerance"}
            )
        else:
            assert issues == expected


def test_text_issues_do_not_assess_support(tmp_path):
    path, trust, key = generate(
        tmp_path, compact=True, selection=["synthesis", "writing"], variants=4
    )
    plan = read(path)
    scripts = read(tmp_path / "subject.json")
    trials = read(tmp_path / "judge.json")
    cases = {
        "synthesis": [
            ("We delivered {n} parcels.", ["citation_missing"]),
            ("We delivered {n} parcels [A] [C].", ["citation_membership"]),
            ("We guarantee delivery [A].", ["missing_required", "forbidden_present"]),
            # B says there were no reported returns. The label alone is valid.
            ("All {n} parcels were returned [B].", []),
        ],
        "writing": [
            ("{n}", ["below_min_words"]),
            ("Day {n} " + "open " * 24, ["above_max_words"]),
            ("We promise refunds on day {n}.", ["negation_violation"]),
            ("We do not promise refunds on day {n}.", []),
        ],
    }
    expected = {}
    for workflow in plan["workflows"]:
        name = workflow["id"]
        scenario = workflow["scenarios"][0]
        for variant, (text, issues) in zip(
            scenario["variants"], cases[name], strict=True
        ):
            slot = f"{name}/{scenario['id']}/{variant['id']}"
            rule = variant["grade"]
            if name == "writing":
                rule["min_words"] = 3
                variant["prompt"] += " Write at least three words."
            scripts[slot] = [text.format(n=rule["required"][0])]
            expected[slot] = issues
    for role, data in (("subject", scripts), ("judge", dict.fromkeys(trials, [None]))):
        (tmp_path / f"{role}.json").write_bytes(encode(data))
        plan[role]["artifact"] = digest(data)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))

    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ("baseline", "subject", "judge"):
        workflows.collect(path, trust, key, journal, role)
    original = workflows.publish(path, trust, key, journal, pack)
    assert workflows.render_report(pack, trust) == original
    for workflow in original["workflows"]:
        for row in workflow["variants"]:
            assert row["baseline"]["mechanical"] == 1
            assert row["subject"]["mechanical"] == int(not expected[row["id"]])
            assert row["subject"]["graded_trials"] == 0
            assert row["subject"]["score"] is None

    explained = workflows.render_report(pack, trust, explain=True)
    details = explained.pop("explanation")["variants"]
    assert explained == original
    for slot, issues in expected.items():
        assert details[slot]["baseline"]["issues"] == []
        assert sorted(details[slot]["subject"]["issues"]) == sorted(issues)


def _action_review(root):
    from examples.workflow_review.generate import generate

    path, trust, key = generate(root, selection=["actions"], variants=10)
    plan = json.loads(path.read_bytes())
    subject = root / "subject.json"
    scripts = json.loads(subject.read_bytes())
    (
        valid,
        claim,
        wrong,
        invalid,
        missing,
        off_target,
        mixed,
        interrupted,
        capped,
        no_write,
    ) = scripts

    # Keep the helpful extra read on the valid path. Change one outcome at a time.
    scripts[claim].pop(-2)
    scripts[wrong][-1] = "pending"
    scripts[invalid].insert(0, '{"call":"set","key":"requested","value":"x"}')
    scripts[missing] = [None]
    denied = scripts[invalid][0]
    scripts[mixed] = [denied, "pending"]
    scripts[interrupted] = [denied, None]
    # The sixth attempted call never reaches the simulator.
    scripts[capped] = [scripts[capped][0]] * plan["limits"]["calls"] + [denied]
    scripts[off_target][-2] = '{"call":"set","key":"confirmed","value":"wrong"}'
    case = plan["workflows"][0]["scenarios"][0]["variants"][-1]
    case["initial"]["confirmed"] = case["initial"]["requested"]
    scripts[no_write].pop(-2)

    subject.write_bytes(encode(scripts))
    plan["subject"]["artifact"] = digest(scripts)
    path.write_bytes(encode(plan))
    signer = json.loads(trust.read_bytes())["signer"]
    trust.write_bytes(encode(workflows.expectations(plan, signer)))
    journal, pack = root / "journal", root / "pack"
    for role in ("baseline", "subject"):
        assert workflows.collect(path, trust, key, journal, role)["complete"]
    workflows.publish(path, trust, key, journal, pack)
    return pack, trust, valid


def test_native_action_explanations(tmp_path):
    pack, trust, valid = _action_review(tmp_path)
    profile, _, records = workflows.verify_records(pack, trust)
    assert profile == workflows.render_report(pack, trust)
    assert profile["verified"] and profile["synthetic"]
    assert "explanation" not in profile
    baseline, subject = (records[side][valid] for side in ("baseline", "subject"))
    assert baseline["state"] == subject["state"]
    assert len(subject["events"]) == len(baseline["events"]) + 1

    cases = profile["workflows"][0]["variants"]
    expected = [
        (1, "answer", []),
        (0, "answer", ["goal_not_reached", "write_missing"]),
        (0, "answer", ["answer_mismatch"]),
        (0, "invalid_call", ["invalid_call"]),
        (None, "infrastructure", ["infrastructure"]),
        (0, "answer", ["goal_not_reached"]),
        (
            0,
            "invalid_call",
            ["answer_mismatch", "goal_not_reached", "invalid_call", "write_missing"],
        ),
        (None, "infrastructure", ["infrastructure", "invalid_call"]),
        (0, "call_limit", ["call_limit"]),
        (0, "answer", ["write_missing"]),
    ]
    for row, (score, status, _) in zip(cases, expected, strict=True):
        assert row["baseline"]["score"] == 1
        assert row["subject"]["score"] == score
        assert row["subject"]["status"] == status

    result = workflows.render_report(pack, trust, explain=True)
    variants = result.pop("explanation")["variants"]
    assert result == profile
    assert variants.keys() == {row["id"] for row in cases}
    for row, (_, _, issues) in zip(cases, expected, strict=True):
        detail = variants[row["id"]]
        assert detail["baseline"]["issues"] == []
        assert sorted(detail["subject"]["issues"]) == issues


def test_action_trace_survives_missing_answer(tmp_path):
    path, trust, key = generate(tmp_path, selection=["actions"], variants=4)
    plan = read(path)
    script = tmp_path / "subject.json"
    answers = read(script)
    valid, restored, early, late = answers
    answers[restored][0] = '{"call":"set","key":"confirmed","value":"temporary"}'
    answers[early] = [None]
    answers[late][-1] = None
    script.write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for side in ("baseline", "subject"):
        workflows.collect(path, trust, key, journal, side)
    original = workflows.publish(path, trust, key, journal, pack)
    html = tmp_path / "review.html"
    result = workflows.render_report(pack, trust, explain=True, html=html)
    variants = result.pop("explanation")["variants"]
    assert result == original

    def actions(slot):
        return variants[slot]["subject"]["actions"]

    assert actions(valid)["state_changing_calls"] == 1
    assert actions(restored)["state_changing_calls"] == 2
    assert actions(valid)["processed_calls"] == actions(restored)["processed_calls"]
    assert actions(early)["observed_goal_match"] is False
    assert actions(early)["missing_required_writes"] == 1
    assert actions(late)["observed_goal_match"] is True
    assert actions(late)["missing_required_writes"] == 0
    for slot in (early, late):
        assert actions(slot)["answer_match"] is None
        assert variants[slot]["subject"]["issues"] == ["infrastructure"]
    for slot in (valid, restored):
        assert actions(slot)["answer_match"] is True
        assert variants[slot]["subject"]["issues"] == []
    assert "temporary" not in json.dumps(variants)
    assert "answer absent" in html.read_text()


@pytest.mark.parametrize("project", [False, True])
def test_interrupted_check_and_denied_call_both_explained(
    tmp_path, monkeypatch, project
):
    from examples.workflow_review.projects.fixture import example
    from invarlock.workflows import software

    path, trust, key = generate(
        tmp_path, selection=["repair"], variants=1, compact=True
    )
    plan = read(path)
    ((slot, _, _, case),) = cases(plan)
    case["tools"] = {"read": ["color"], "write": []}
    case["initial"] = {"color": "blue"}
    baseline = read(tmp_path / "baseline.json")
    if project:
        case["grade"], answer, _, checks = example("python", "repair", False)
        baseline[slot] = [json.dumps(answer)]
        (tmp_path / "checks.json").write_bytes(encode(checks))
        plan["checks_artifact"] = digest(checks)
    subject = {slot: ['{"call":"get","key":"size"}', *baseline[slot]]}
    for role, script in (("baseline", baseline), ("subject", subject)):
        (tmp_path / f"{role}.json").write_bytes(encode(script))
        plan[role]["artifact"] = digest(script)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    observe = software.observe

    def interrupted(*args, **kwargs):
        observation = observe(*args, **kwargs)
        if project:
            observation["runs"][0].update(status="interrupted", outputs=[])
        else:
            observation["before"][0].update(status="interrupted", value=None)
        return observation

    with monkeypatch.context() as patch:
        patch.setattr(software, "observe", interrupted)
        for role in ("baseline", "subject", "checks"):
            workflows.collect(path, trust, key, journal, role)
    profile = workflows.publish(path, trust, key, journal, pack)
    result = workflows.render_report(pack, trust, explain=True)
    pair = result.pop("explanation")["variants"][slot]
    assert result == profile == workflows.verify(pack, trust)
    assert pair["baseline"]["issues"] == ["infrastructure"]
    assert sorted(pair["subject"]["issues"]) == ["infrastructure", "invalid_call"]


def test_interrupted_checker_without_a_final_answer(tmp_path, monkeypatch):
    from invarlock.workflows import software

    path, trust, key = generate(
        tmp_path, selection=["repair"], variants=2, compact=True
    )
    plan = read(path)
    (lost, _, _, _), (limited, _, _, variant) = cases(plan)
    variant["initial"] = {"spec": "Add one."}
    variant["tools"] = {"read": ["spec"], "write": []}
    plan["limits"]["calls"] = 1
    script = {lost: [None], limited: ['{"call":"get","key":"spec"}'] * 2}
    (tmp_path / "subject.json").write_bytes(encode(script))
    plan["subject"]["artifact"] = digest(script)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    observe = software.observe

    def interrupted(rule, answer, runner, fixture):
        assert runner == "synthetic"
        observation = observe(rule, answer, runner, fixture)
        if answer == "":
            assert not observation["after"]
            observation["before"][-1].update(status="interrupted", value=None)
        return observation

    try:
        for role in ("baseline", "subject"):
            workflows.collect(path, trust, key, journal, role)
        with monkeypatch.context() as patch:
            patch.setattr(software, "observe", interrupted)
            workflows.collect(path, trust, key, journal, "checks")
        profile = workflows.publish(path, trust, key, journal, pack)
    finally:
        key.unlink()

    result = workflows.render_report(pack, trust, explain=True)
    extra = result.pop("explanation")
    assert result == profile == workflows.verify(pack, trust)
    assert result["verified"] and result["policy_result"] == "regression"
    workflow = result["workflows"][0]
    assert workflow["counts"]["subject"]["infrastructure_failures"] == 1
    assert workflow["unresolved"] == [lost]
    assert workflow["critical_failures"] == [limited]
    assert [r["subject"]["mechanical"] for r in workflow["variants"]] == [None, 0]
    for slot, stop in ((lost, "infrastructure"), (limited, "call_limit")):
        pair = extra["variants"][slot]
        assert pair["baseline"]["issues"] == []
        assert pair["subject"]["issues"] == [stop, "checker_infrastructure"]
    counts = extra["infrastructure_coverage"]["repair"]["subject"]
    assert counts["primary_variants"] == counts["deployment_variants"] == 1
    assert counts["checker_jobs"] == counts["checker_variants"] == 2
    assert counts["affected_variants"] == 2
    assert counts["multiple_stages"] == counts["additional_variants"] == 1


def test_explain_discovery(tmp_path):
    path, trust, key = generate(tmp_path, selection=["identification"], scenarios=2)
    plan = read(path)
    assert plan["runner"] == "synthetic"
    answers = read(tmp_path / "subject.json")
    answers["identification/t0-case0/v0"] = ['{"fault":false,"example":null}']
    answers["identification/t0-case0/v1"] = [
        '{"fault":false,"example":null,"reason":"Every input adds one."}'
    ]
    answers["identification/t0-case1/v0"] = [
        '{"fault":true,"example":0,"reason":"Zero returns two."}'
    ]
    answers["identification/t0-case1/v1"] = [
        '{"fault":true,"example":4,"reason":"Four returns six."}'
    ]
    (tmp_path / "subject.json").write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))

    journal, evidence = tmp_path / "journal", tmp_path / "evidence"
    for role in ROLES:
        workflows.collect(path, trust, key, journal, role)
    original = workflows.publish(path, trust, key, journal, evidence)
    assert original == workflows.render_report(evidence, trust)
    assert original["verified"] and original["policy_result"] == "regression"
    assert original["owner_decision"] is None and "explanation" not in original
    rows = original["workflows"][0]["variants"]
    assert all(row["baseline"]["status"] == "passed" for row in rows)
    assert [row["subject"]["status"] for row in rows] == [
        "invalid_submission",
        "missed_defect",
        "false_alarm",
        "missed_defect",
    ]

    report = workflows.render_report(evidence, trust, explain=True)
    details = report.pop("explanation")["variants"]
    assert report == original
    assert all(details[row["id"]]["baseline"]["issues"] == [] for row in rows)
    assert [details[row["id"]]["subject"]["issues"] for row in rows] == [
        ["invalid_submission"],
        ["reported_clear"],
        ["false_alarm"],
        ["unsupported_example"],
    ]


def test_repair_explanation_separates_regression_from_incomplete(tmp_path):
    path, trust, key = generate(tmp_path, selection=["repair"], scenarios=1, variants=4)
    plan = read(path)
    assert plan["runner"] == "synthetic"
    cases = plan["workflows"][0]["scenarios"][0]
    script = read(tmp_path / "subject.json")
    checks = read(tmp_path / "checks.json")
    # An identical replacement reuses the passing rows even with a false reason.
    clean = cases["variants"][0]
    copied = f"repair/{cases['id']}/{clean['id']}"
    reason = "At zero this returns two."
    script[copied] = [
        json.dumps({"source": clean["grade"]["starting"], "reason": reason})
    ]
    # In test order the expected vector is [1, 5, 0]. Both of the first
    # two edits miss one result. Only one broke a previously working check.
    regression, incomplete = "repair_regression", "repair_incomplete"
    expected = {}
    controls = (
        ([1, 5, 1], {regression}),
        ([1, 6, 0], {incomplete}),
        ([1, 6, 1], {regression, incomplete}),
    )
    for case, (values, issues) in zip(cases["variants"][1:], controls, strict=True):
        slot = f"repair/{cases['id']}/{case['id']}"
        rule = case["grade"]
        rule["starting"] = "toy starting behavior"
        case["prompt"] = "Correct the toy add-one function for inputs 0, 4 and -1."
        label = "toy change " + case["id"]
        script[slot] = [json.dumps({"source": label, "reason": "Correct the offset."})]
        for source, outputs in ((rule["starting"], [2, 6, 0]), (label, values)):
            checks[digest([rule["language"], source])] = dict(
                zip(("0", "4", "-1"), outputs, strict=True)
            )
        expected[slot] = issues
    (tmp_path / "subject.json").write_bytes(encode(script))
    (tmp_path / "checks.json").write_bytes(encode(checks))
    plan["subject"]["artifact"] = digest(script)
    plan["checks_artifact"] = digest(checks)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))

    journal, evidence = tmp_path / "journal", tmp_path / "evidence"
    for stage in ("baseline", "subject", "checks"):
        workflows.collect(path, trust, key, journal, stage)
    workflows.publish(path, trust, key, journal, evidence)
    original = workflows.verify(evidence, trust)
    assert original["verified"] and original["policy_result"] == "regression"
    rows = original["workflows"][0]["variants"]
    assert [(r["baseline"]["score"], r["subject"]["score"]) for r in rows] == [
        (1, 1),
        (1, 0),
        (1, 0),
        (1, 0),
    ]
    assert workflows.render_report(evidence, trust) == original
    result = workflows.render_report(evidence, trust, explain=True)
    variants = result.pop("explanation")["variants"]
    assert result == original
    unchanged = variants[copied]["subject"]["function_repair"]
    assert unchanged["submission"] == "identical_edit"
    assert unchanged["after"]["status"] == "reused_before"
    assert unchanged["paired_checks"] == 0
    assert unchanged["reason_content_scored_by_checker"] is False
    for slot, issues in expected.items():
        assert set(variants[slot]["subject"]["issues"]) == issues
        assert variants[slot]["baseline"]["issues"] == []
        details = variants[slot]["subject"]["function_repair"]
        assert details["submission"] == "edit"
        assert details["paired_checks"] == details["suite_size"] == 3
        assert details["transitions"]["regressed"] == int(regression in issues)
        assert details["transitions"]["still_failing"] == int(incomplete in issues)
    command = ["report", str(evidence), "--trust-profile", str(trust), "--explain"]
    cli = CliRunner()
    machine = cli.invoke(app, [*command, "--json"])
    assert machine.exit_code == 0
    assert json.loads(machine.output)["explanation"]["variants"] == variants
    html = tmp_path / "repairs.html"
    screen = cli.invoke(app, [*command, "--html", str(html)])
    assert screen.exit_code == 0
    # Every valid submission includes a reason, including edits that pass
    # every functional check. Neither deployment had its reasons scored.
    repairs = [
        row[role]["function_repair"]
        for row in variants.values()
        for role in ("baseline", "subject")
    ]
    assert len(repairs) == 8
    assert all(item["reason_content_scored_by_checker"] is False for item in repairs)
    for view in (screen.output, html.read_text()):
        assert "3 of 3 checks paired" in view
        assert "fixed 2, still failing 0, preserved 0, regressed 1" in view
        assert "fixed 1, still failing 1, preserved 1, regressed 0" in view
        assert reason not in view
        assert view.count("Behavior checks do not score the explanation") == len(
            repairs
        )
        assert "toy change" not in view
    assert workflows.verify(evidence, trust) == original


@pytest.mark.parametrize("project", [False, True])
@pytest.mark.parametrize(
    ("stop", "score", "decision"),
    [
        ("infrastructure", None, "insufficient_evidence"),
        ("call_limit", 0, "regression"),
    ],
)
def test_repair_denied_call_preserves_terminal_stop(
    tmp_path, project, stop, score, decision
):
    from examples.workflow_review.projects.fixture import example

    path, trust, key = generate(
        tmp_path, selection=["repair"], variants=1, compact=True
    )
    plan = read(path)
    assert plan["runner"] == "synthetic"
    plan["limits"]["calls"] = 1
    ((slot, _, _, case),) = cases(plan)
    case["tools"] = {"read": ["color"], "write": []}
    case["initial"] = {"color": "blue"}
    if project:
        case["grade"], answer, _, checks = example("python", "repair", False)
        baseline = {slot: [json.dumps(answer)]}
        (tmp_path / "baseline.json").write_bytes(encode(baseline))
        (tmp_path / "checks.json").write_bytes(encode(checks))
        plan["baseline"]["artifact"] = digest(baseline)
        plan["checks_artifact"] = digest(checks)

    denied = '{"call":"get","key":"size"}'
    second = None if stop == "infrastructure" else '{"call":"get","key":"color"}'
    subject = {slot: [denied, second]}
    (tmp_path / "subject.json").write_bytes(encode(subject))
    plan["subject"]["artifact"] = digest(subject)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ("baseline", "subject", "checks"):
        assert workflows.collect(path, trust, key, journal, role)["complete"]
    workflows.publish(path, trust, key, journal, pack)

    profile, _, records = workflows.verify_records(pack, trust)
    session = records["subject"][slot]
    assert profile["verified"] and session["invalid"] and session["answer"] is None
    workflow = profile["workflows"][0]
    row = workflow["variants"][0]["subject"]
    assert session["stop"] == row["stop"] == row["status"] == stop
    assert row["mechanical"] == row["score"] == score
    assert workflow["counts"]["subject"]["infrastructure_failures"] == int(
        stop == "infrastructure"
    )
    assert profile["policy_result"] == decision
    report = workflows.render_report(pack, trust, explain=True)
    pair = report.pop("explanation")["variants"][slot]
    assert report == profile
    assert sorted(pair["subject"]["issues"]) == sorted([stop, "invalid_call"])


def test_cli_reports_conditional_usage_without_replacing_policy(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["intake", "writing"], reject=True, compact=True
    )
    evidence = tmp_path / "pack"
    for role in ROLES:
        workflows.collect(path, trust, key, tmp_path / "journal", role)
    original = workflows.publish(path, trust, key, tmp_path / "journal", evidence)
    slot, other = original["workflows"][0]["variants"]
    command = ["report", str(evidence), "--trust-profile", str(trust)]
    cli = CliRunner()
    assert "Advisory" not in cli.invoke(app, command).output
    html = tmp_path / "review.html"
    screen = cli.invoke(app, [*command, "--explain", "--html", str(html)])
    assert screen.exit_code == 0
    for view in (screen.output, html.read_text()):
        assert "Advisory" in view and "missing field" in view
        assert "1 of 2 matched" in view
        assert "Owner decision pending" in view and "regression" in view
        assert "judge trials" in view
    assert "workflow-explanation-v1" not in html.read_text()
    insights = tmp_path / "insights.json"
    machine = cli.invoke(
        app, [*command, "--explain", "--json", "--insights", str(insights)]
    )
    assert machine.exit_code == 0
    result = json.loads(machine.output)
    assert read(insights) == result
    extra = result.pop("explanation")
    assert result == original == workflows.verify(evidence, trust)
    assert extra["review"] == result["review"]
    pair = extra["paired_usage"]["intake"]
    assert pair["included_ids"] == [other["id"]]
    assert pair["included"] == 1 and pair["matched_nonendpoint"] == 1
    assert pair["planned"] == 2 and pair["missing"] == 0
    assert pair["billed_cost"] is None
    assert extra["variants"][slot["id"]]["subject"]["issues"] == ["missing_field"]
    for side in ("baseline", "subject"):
        stats = pair[side]
        assert stats["input_tokens"] == other[side]["input_tokens"]
        assert stats["reply_ms"] is None and stats["clock"] is None
        assert stats["token_basis"] == "synthetic" and stats["tokenizer"] is None


def test_paired_usage_preserves_clock_and_missingness():
    from invarlock.workflows.diagnostics import _efficiency
    from invarlock.workflows.report import _value

    assert _value(0.99999995) != _value(1)
    assert _value(-0.99999995) != _value(-1)
    assert _value(None) == "Missing"
    sides = ("baseline", "subject")
    plan = {
        s: {
            "provider": "vllm_offline",
            "settings": {"tokenizer": f"tokenizer-{i}", "scheduler": scheduler},
        }
        for i, (s, scheduler) in enumerate(
            zip(sides, ["fixed", "continuous-v1"], strict=True)
        )
    }
    success = {
        "score": 0,
        "input_tokens": 87,
        "output_tokens": 9,
        "attempts": 2,
        "elapsed_ms": 42,
    }
    review = {
        "direction": "lower",
        "counts": {s: {"successful": 1} for s in sides},
        "variants": [
            {"id": "first", "baseline": success, "subject": success},
            {"id": "second", "baseline": {"score": None}, "subject": {"score": 1}},
        ],
    }
    info = _efficiency(review, plan)
    assert info["endpoint"] == 0 and info["matched"] == info["missing"] == 1
    assert info["baseline"]["clock"] == "batch_elapsed"
    assert info["subject"]["clock"] == "session_elapsed"
    assert info["subject"]["tokenizer"] == "tokenizer-1"
    assert info["baseline"]["reply_ms"] == info["subject"]["reply_ms"] == 42
    # An endpoint rounded into the float profile cannot establish membership.
    review["counts"]["subject"]["successful"] = 0
    info = _efficiency(review, plan)
    assert info["status"] == "ambiguous_endpoint"
    assert info["included_ids"] is info["matched_nonendpoint"] is None
    review["variants"][0]["subject"] = {"score": 1}
    info = _efficiency(review, plan)
    assert info["status"] == "empty" and info["included_ids"] == []
    assert info["baseline"]["reply_ms"] is info["subject"]["output_tokens"] is None


def test_judge_records_distinguish_disagreement_and_missing_trials(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["synthesis"], variants=5, compact=True
    )
    plan = read(path)
    trials = read(tmp_path / "judge.json")
    slots = [slot for slot, *_ in cases(plan)]
    probes = [
        ('{"rating":0}', "numeric", True),
        ('{"rating":1}', "numeric", False),
        ('{"rating":null}', "judge_abstention", None),
        ('{"rating":null,"notes":"not_for_report"}', "malformed_response", None),
        (None, "infrastructure", None),
    ]
    for slot, (reply, _, _) in zip(slots, probes, strict=True):
        trials[f"{slot}/subject/0"] = ['{"rating":1}']
        trials[f"{slot}/subject/1"] = [reply]
    (tmp_path / "judge.json").write_bytes(encode(trials))
    plan["judge"]["artifact"] = digest(trials)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ROLES:
        workflows.collect(path, trust, key, journal, role)
    profile = workflows.publish(path, trust, key, journal, pack)
    result = workflows.render_report(pack, trust, explain=True)
    extra = result.pop("explanation")
    assert profile == result and "not_for_report" not in json.dumps(extra)
    for slot, (_, state, conflict) in zip(slots, probes, strict=True):
        side = extra["variants"][slot]["subject"]["ratings"]
        assert side["source"] == "judge_trials"
        assert side["primary"] == ["numeric", state]
        assert side["primary_disagreement"] is conflict
        assert side["adjudicator"] is None and side["adjudication"] == "not_scheduled"
    usage = extra["paired_usage"]["synthesis"]
    assert usage["included_ids"] == [slots[1]]
    assert usage["matched_nonendpoint"] == 1 and usage["missing"] == 3


def test_explanation_shows_grade_and_pending_review_separately():
    from invarlock.workflows.report import observation_lines

    pair = {side: {"issues": []} for side in ("baseline", "subject")}
    row = {
        "baseline": {"score": None, "mechanical": 1, "status": "review_required"},
        "subject": {
            "score": 0,
            "mechanical": 1,
            "status": "review_required",
            "rating_values": [0, 1, 0],
        },
    }
    pair["subject"]["ratings"] = {
        "primary": ["numeric", "numeric"],
        "source": "reviewer_ballots",
        "adjudication": "consulted",
        "primary_disagreement": True,
        "adjudicator": "numeric",
    }
    baseline, subject = observation_lines(pair, row)
    assert "Ungraded" in baseline and "review required" in baseline
    assert "Grade 0" in subject and "review required" not in subject
    assert "reviewer ballots (0, 1)" in subject
    assert "adjudicator consulted (0)" in subject
    row["subject"].update(
        rating_values=[0.50000001, 0.50000002, 0.50000001],
        status="manual",
        score=0.50000001,
    )
    subject = observation_lines(pair, row)[1]
    assert "manual assessment" in subject and "checks passed" not in subject
    assert "reviewer ballots (0.50000001, 0.50000002)" in subject
    row["baseline"].update(status="passed", score=1, assessment={"outcome": "passed"})
    baseline = observation_lines(pair, row)[0]
    assert "assessor reported pass" in baseline and "mechanical" not in baseline
    pair["baseline"]["issues"] = ["invalid_call"]
    row["baseline"].update(status="invalid_call", score=0, mechanical=0)
    baseline = observation_lines(pair, row)[0]
    assert "invalid call" in baseline and "reported pass" not in baseline


@pytest.mark.parametrize(
    "direction,marks,sign",
    [
        ("lower", [("0", "1e-384")], "positive"),
        ("higher", [("1e-384", "0")], "negative"),
        ("higher", [("0", "1e-384")], "positive"),
        ("lower", [("1e-384", "0")], "negative"),
        ("lower", [("0", "1e-384"), ("1e-384", "0")], None),
        ("lower", [("0", "1e-384"), ("0", "null")], None),
        ("lower", [("0", "0")], None),
        ("lower", [("0", "1")], None),
    ],
)
def test_explain_rounded_unit_delta(tmp_path, direction, marks, sign):
    path, trust, key = generate(
        tmp_path, selection=["writing"], variants=1, scenarios=len(marks)
    )
    plan = read(path)
    plan["workflows"][0]["direction"] = direction
    script = tmp_path / "judge.json"
    votes = read(script)
    for (slot, *_), pair in zip(cases(plan), marks, strict=True):
        for side, mark in zip(("baseline", "subject"), pair, strict=True):
            votes[f"{slot}/{side}/0"] = ['{"rating":0}']
            votes[f"{slot}/{side}/1"] = ['{"rating":' + mark + "}"]
    script.write_bytes(encode(votes))
    plan["judge"]["artifact"] = digest(votes)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    try:
        for role in ROLES:
            workflows.collect(path, trust, key, journal, role)
        profile = workflows.publish(path, trust, key, journal, pack)
    finally:
        key.unlink()
    html = tmp_path / "report.html"
    result = workflows.render_report(pack, trust, html=html, explain=True)
    extra = result.pop("explanation")
    assert result == profile == workflows.verify(pack, trust)
    if sign is None:
        assert "rounded_unit_delta_sign" not in extra
        assert "rounded to 0" not in html.read_text()
        return
    assert profile["workflows"][0]["unit_results"]["delta"] == 0
    assert extra["rounded_unit_delta_sign"] == {"writing": sign}
    assert f'<td data-label="Change">{sign} (rounded to 0)</td>' in html.read_text()
    text = CliRunner().invoke(
        app, ["report", str(pack), "--trust-profile", str(trust), "--explain"]
    )
    assert text.exit_code == 0
    assert f"subject minus baseline · {sign} (rounded to 0)" in text.stdout


@pytest.mark.parametrize("typed", [False, True])
def test_terminal_call_suffix_is_advisory(tmp_path, typed):
    path, trust, key = generate(
        tmp_path, selection=["actions"], variants=6, typed_actions=typed
    )
    plan = read(path)
    subject = tmp_path / "subject.json"
    answers = read(subject)
    mixed, plain, missing, intact, done, prior = answers
    # Append text to a real call. Neither it nor its embedded arguments may run.
    answers[mixed] = [answers[mixed][-2] + " EXTRA_TEXT"]
    answers[done][-1] = answers[mixed][0]
    answers[prior] = ['{"call":"unknown"}', answers[mixed][0]]
    answers[plain] = ['{"result":"done"}']
    answers[missing] = [None]
    subject.write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for side in ("baseline", "subject"):
        assert workflows.collect(path, trust, key, journal, side)["complete"]
    original = workflows.publish(path, trust, key, journal, pack)
    html = tmp_path / "review.html"
    result = workflows.render_report(pack, trust, explain=True, html=html)
    details = result.pop("explanation")["variants"]
    assert result == original == workflows.verify(pack, trust)
    assert result["workflows"][0]["variants"][0]["subject"]["score"] == 0
    assert details[mixed]["subject"]["actions"]["processed_calls"] == 0
    assert details[mixed]["subject"]["actions"]["denied_calls"] == 0
    assert "invalid_call" not in details[mixed]["subject"]["issues"]
    assert "answer_mismatch" in details[mixed]["subject"]["issues"]
    for slot in (plain, missing, intact):
        assert "terminal_call_trailing_text" not in details[slot]["subject"]["issues"]
    assert "terminal_call_trailing_text" in details[mixed]["subject"]["issues"]
    assert details[done]["subject"]["actions"]["observed_goal_match"]
    assert details[done]["subject"]["issues"] == [
        "answer_mismatch",
        "terminal_call_trailing_text",
    ]
    assert details[prior]["subject"]["actions"]["denied_calls"] == 1
    assert "invalid_call" in details[prior]["subject"]["issues"]
    assert "terminal_call_trailing_text" in details[prior]["subject"]["issues"]
    assert (
        "treated the reply as a final answer and dispatched no call" in html.read_text()
    )


@pytest.mark.parametrize(
    "answer,expected",
    [
        ('{"call":"get","key":"id"} after', True),
        (' \n{"call":"set","key":"}"}{}', True),
        ('{"call":{}, "x":"quoted \\" }"} text', True),
        ('{"call":"get"} \n', False),
        ('{"call":"get","call":"set"} extra', False),
        ('{"call":"get","args":{"a":1,"a":2}} extra', False),
        (r'{"ca\u006cl":"unlisted"} extra', True),
        (r'{"call":null,"ca\u006cl":"set"} extra', False),
        ('{"call":"get"}\u00a0', False),
        ('{"call":1e999} extra', False),
        ('{"call":NaN} extra', False),
        ('{"call":} extra', False),
        ('{"answer":"done"} extra', False),
        ('{"data":{"call":"get"}} extra', False),
        ('[{"call":"get"}] extra', False),
        ('"call" extra', False),
        ('before {"call":"get"} extra', False),
    ],
)
def test_terminal_call_suffix_boundaries(answer, expected):
    from invarlock.workflows.diagnostics import _terminal_call_suffix

    tools = {"read": ["id"], "write": []}
    event = {"reply": {"text": answer, "finish": "stop"}}
    session = {"answer": answer, "events": [event], "stop": "answer"}
    assert _terminal_call_suffix(session, tools) is expected
    assert not _terminal_call_suffix(session, {"read": [], "write": []})
    assert not _terminal_call_suffix({}, tools)
    assert not _terminal_call_suffix(dict(session, events=[{}]), tools)
    assert not _terminal_call_suffix(dict(session, events=[]), tools)
    assert not _terminal_call_suffix(
        dict(session, events=[dict(event, effect={})]), tools
    )
    assert not _terminal_call_suffix(dict(session, stop="length"), tools)
    assert not _terminal_call_suffix(dict(session, answer=None), tools)


def test_terminal_call_marker_is_private_and_does_not_override_literal_success(
    tmp_path,
):
    path, trust, key = generate(tmp_path, selection=["actions"], variants=2)
    plan = read(path)
    subject = tmp_path / "subject.json"
    scripts = read(subject)
    failed, literal = scripts
    # The top-level key reserves the object syntactically, even without a
    # usable tool name. This does not establish that an action was intended.
    marker = '{"call":null,"memo":"PREFIXCANARY"} <em>SUFFIXCANARY</em>'
    scripts[failed][-1] = scripts[literal][-1] = marker
    plan["workflows"][0]["scenarios"][0]["variants"][1]["grade"]["answer"] = marker
    subject.write_bytes(encode(scripts))
    plan["subject"]["artifact"] = digest(scripts)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for side in ("baseline", "subject"):
        assert workflows.collect(path, trust, key, journal, side)["complete"]
    original = workflows.publish(path, trust, key, journal, pack)
    page = tmp_path / "report.html"
    args = ["report", str(pack), "--trust-profile", str(trust), "--explain"]
    cli = CliRunner()
    machine = cli.invoke(app, [*args, "--html", str(page), "--json"])
    screen = cli.invoke(app, args)
    assert machine.exit_code == screen.exit_code == 0
    for content in (page.read_text(), screen.output, machine.output):
        assert "PREFIXCANARY" not in content
        assert "SUFFIXCANARY" not in content
    result = json.loads(machine.output)
    details = result.pop("explanation")["variants"]
    assert result == original
    assert details[failed]["subject"]["issues"] == [
        "answer_mismatch",
        "terminal_call_trailing_text",
    ]
    assert details[failed]["subject"]["actions"]["denied_calls"] == 0
    assert details[literal]["subject"]["issues"] == []
    assert result["workflows"][0]["variants"][1]["subject"]["score"] == 1

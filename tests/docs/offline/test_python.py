"""Execute selected Python examples with fresh, local inputs."""

import pytest

from invarlock.evaluation_records.templates import example_project
from invarlock.judge_measurements.contracts import JudgeMeasurementContractError
from tests.core.test_native_judge_transaction import _completed_measurements, _recipe
from tests.docs.offline.commands import block, read, run


def _joint_slice_example():
    code = block("docs/user-guide/captured-results.md", "joint_slices =", "python")
    scope = {}
    exec(code, scope)
    return scope


def test_joint_slices_expose_losses_hidden_by_individual_slices(capsys):
    scope = _joint_slice_example()
    assert capsys.readouterr().out.splitlines() == [
        "pass with individual slices",
        "regression with joint slices",
        "en-chat",
        "es-email",
    ]
    individual = scope["individual"]
    combined = scope["combined"]
    assert individual["decision"] == "pass"
    assert combined["decision"] == "regression"
    rows = {row["slice"]: row for row in combined["metrics"]}
    assert len(rows) == len(combined["metrics"]) == 9
    assert len(individual["metrics"]) == 5
    assert {row["slice"] for row in individual["metrics"]} == {
        "overall",
        "en",
        "es",
        "chat",
        "email",
    }
    for row in individual["metrics"]:
        assert rows[row["slice"]] == row
        assert row["count"] == (400 if row["slice"] == "overall" else 200)
        assert row["baseline_mean"] == row["subject_mean"] == 0.8
        assert row["delta"] == 0 and row["decision"] == "pass"

    for name, change in {
        "en-chat": -0.2,
        "en-email": 0.2,
        "es-chat": 0.2,
        "es-email": -0.2,
    }.items():
        row = rows[name]
        assert row["count"] == 100
        assert row["baseline_mean"] == 0.8
        assert row["delta"] == pytest.approx(change)
        assert row["decision"] == ("regression" if change < 0 else "pass")
        assert (row["interval"]["lower"] < -0.1) == (change < 0)


@pytest.mark.parametrize(
    ("counts", "losses"),
    [([100, 60, 60, 100], {"en-email", "es-chat"}), ([80] * 4, set())],
)
def test_joint_slices_follow_the_affected_groups(counts, losses):
    from invarlock.engine import compare_runs

    scope = _joint_slice_example()
    subject = scope["synthetic_run"]("subject", "b", counts)
    result = compare_runs(scope["baseline"], subject, scope["joint_policy"])
    assert result["decision"] == ("regression" if losses else "pass")
    assert len(result["metrics"]) == 9
    assert {
        row["slice"]: row["decision"]
        for row in result["metrics"]
        if row["decision"] != "pass"
    } == dict.fromkeys(losses, "regression")


def _move_mistakes(scope, count, *, only=None):
    """Shift the block of 80 correct answers within each selected subgroup."""
    subject = scope["synthetic_run"]("subject", "b", [80] * 4)
    for row in subject["records"]:
        if only is None or row["metadata"] == only:
            index = int(row["id"].rsplit("-", 1)[1])
            row["output"] = "yes" if count <= index < 80 + count else "no"
    return subject


def test_equal_individual_results_can_hide_different_joint_decisions():
    from invarlock.engine import compare_runs

    scope = _joint_slice_example()
    subject = _move_mistakes(scope, 10)
    result = compare_runs(scope["baseline"], subject, scope["joint_policy"])
    rows = {row["slice"]: row for row in result["metrics"]}
    assert len(rows) == 9
    for row in scope["individual"]["metrics"]:
        assert rows[row["slice"]] == row
    assert scope["combined"]["decision"] == "regression"
    assert result["decision"] == "pass"
    assert all(row["decision"] == "pass" and row["delta"] == 0 for row in rows.values())


def test_joint_slice_interval_depends_on_which_answers_changed():
    from invarlock.engine import compare_runs

    scope = _joint_slice_example()
    subject = _move_mistakes(scope, 20, only={"language": "en", "channel": "chat"})
    result = compare_runs(scope["baseline"], subject, scope["joint_policy"])
    assert result["decision"] == "regression"
    assert all(row["delta"] == 0 for row in result["metrics"])
    (failed,) = [row for row in result["metrics"] if row["decision"] != "pass"]
    assert failed["slice"] == "en-chat"
    assert failed["baseline_mean"] == failed["subject_mean"] == 0.8
    assert failed["interval"]["lower"] == pytest.approx(-0.122, abs=0.0005)


def test_copying_pairs_under_new_ids_changes_the_interval_without_new_questions():
    from invarlock.engine import compare_runs, make_run

    scope = _joint_slice_example()
    group = {"language": "en", "channel": "chat"}
    subject = _move_mistakes(scope, 20, only=group)
    policy = {**scope["policy"], "slices": []}

    def selected(run, copies):
        return make_run(
            [
                {**row, "id": f"{row['id']}-{copy}"}
                for row in run["records"]
                if row["metadata"] == group
                for copy in range(copies)
            ],
            run_id=run["run_id"],
            source=run["source"],
            artifact_digest=run["artifact_digest"],
        )

    for copies, expected, lower in [(1, "regression", -0.122), (2, "pass", -0.087)]:
        baseline = selected(scope["baseline"], copies)
        assert len({r["input"] for r in baseline["records"]}) == 100
        comparison = compare_runs(baseline, selected(subject, copies), policy)
        (row,) = comparison["metrics"]
        assert row["count"] == 100 * copies
        assert row["baseline_mean"] == row["subject_mean"] == 0.8
        assert row["interval"]["lower"] == pytest.approx(lower, abs=0.0005)
        assert comparison["decision"] == row["decision"] == expected


def test_judge_import_preserves_the_retained_source_id():
    from invarlock.engine import prepare_evaluator_judge

    baseline, subject, _ = example_project("classification")
    recipe = _recipe([row["id"] for row in baseline["records"]])
    plan, _ = prepare_evaluator_judge(recipe, baseline, subject)
    retained = _completed_measurements(
        plan=plan, baseline_run=baseline, subject_run=subject
    )
    (source,) = retained["sources"]
    scope = {
        "recipe": recipe,
        "baseline": baseline,
        "subject": subject,
        "source_id": source["source_id"],
        "retained_source_bytes": source["content"].encode(),
    }
    code = block(
        "docs/reference/judge-measurements.md",
        "measurements = import_judge_sources",
        "python",
    )
    exec(code, scope)
    assert scope["measurements"]["trials"] == retained["trials"]
    with pytest.raises(JudgeMeasurementContractError, match="source position"):
        exec(code, {**scope, "source_id": "wrong-source"})


def test_record_mapping_uses_the_original_case_and_run():
    code = block(
        "examples/evaluator-qualification/maintained/CAPTURE.md",
        "for case in original_cases",
        "python",
    )
    case = {"record_id": "case-1", "input": "2+2", "reference": "4", "output": "4"}
    scope = {
        "original_cases": [case],
        "evaluator_package_name": "local-evaluator",
        "evaluator_package_version": "1.0",
        "existing_run_id": "offline-run",
        "model_artifact_digest": "sha256:" + "a" * 64,
    }
    exec(code, scope)
    result = scope["run"]
    assert result["run_id"] == scope["existing_run_id"]
    (record,) = result["records"]
    assert record["id"] == case["record_id"]
    assert (
        record["expected"] == case["reference"] and record["output"] == case["output"]
    )


@pytest.mark.parametrize("constant", [0.1, 1e308])
def test_correlation_example_rejects_constant_features_before_centering(constant):
    code = block("docs/user-guide/diagnostics.md", "def correlation(", "python")
    scope = {}
    exec(code, scope)
    np = scope["np"]
    values = np.column_stack(([-1.0, 0.0, 1.0], np.full(3, constant)))
    with np.errstate(over="raise"), pytest.raises(ValueError, match="must vary"):
        scope["correlation"](values)


@pytest.mark.parametrize(
    "marker",
    [
        "exact_match_sensitivity(",
        "except DiagnosticInputError",
        "print(json.dumps(observation",
        "observation = rmt_observation(samples)",
        'method="smaller_gram"',
        "one = spectral_observation(matrix, rank_limit=1)",
        "aligned = rounding_observation(weights, rewired",
        "relative_change =",
        "def correlation(",
        "observation = variance_observation(",
        "drops = moe_drop_observation(",
        "def affected_tokens(",
        "def affected_positions(",
        "routing = moe_routing_observation(",
        "rounding = rounding_observation(",
        "tie_inputs =",
        "canonical_observation_bytes(",
    ],
)
def test_advisory_examples(tmp_path, marker):
    page = (
        "docs/assurance/decision-semantics.md"
        if marker.startswith("exact_match")
        else "docs/user-guide/diagnostics.md"
    )
    code = block(page, marker, "python")
    output = run(tmp_path, "python - <<'PY'\n" + code + "\nPY")
    if marker.startswith("except"):
        assert "diagnostic input rejected" in output
    if marker.startswith("canonical"):
        observation = read(tmp_path / "observations/subject-spectral.json")
        assert observation["status"] == "observation"

"""Operator-owned project environments. All callbacks below are inert."""

import json
from hashlib import sha256

import pytest

from invarlock.workflows import (
    project_requests,
    projects,
    protected,
    run_external_project_checks,
)
from invarlock.workflows.contracts import digest, encode


def make_case(tmp_path, *, language="python", defect=False, faulty=True):
    suffix = {"python": "py", "typescript": "ts", "go": "go"}[language]
    main, helper = f"count.{suffix}", f"parts/unit.{suffix}"
    files = {main: "count", helper: "single" if faulty else "pair"}
    references = (
        [{**files, helper: name} for name in ("double", "two")]
        if defect and faulty
        else []
    )
    data = {
        "files": files,
        "references": references,
        "tests": [{"input": n, "expected": n * 2} for n in (2, 3)],
    }
    path = tmp_path / "fixture.json"
    path.write_bytes(encode(data))
    driver = "Count objects grouped in pairs."
    environment = {
        "version": 1,
        "language": language,
        "runner": digest("local pair-counting harness"),
        "image": digest("pinned local image"),
        "dependencies": digest({"library": digest("installed library")}),
        "driver": digest(driver),
    }
    suite = {
        "language": language,
        "task": "defect" if defect else "repair",
        "faulty": faulty,
        "entry": main,
        "entry_lines": 1,
        "editable": [main, helper],
        "starting": projects.tree(files),
        "driver": digest(driver),
        "references": [digest(projects.tree(group)) for group in references],
        "environment": digest(environment),
        "count": 2,
        "inputs": digest([2, 3]),
        "expected": digest([4, 6]),
    }
    if defect:
        submission = {
            "finding": "fault",
            "entry": main,
            "line": 1,
            "cause": "Counts one object per pair.",
            "probe": 3,
            "expected": 6,
        }
    elif faulty:
        submission = {"edits": {main: "grouped count", helper: "pair"}}
    else:
        submission = {"edits": {}, "explanation": "Each pair already counts twice."}
    return {
        "suite": suite,
        "answer": json.dumps(submission),
        "asset_path": path,
        "environment": environment,
        "driver": driver,
    }


def simulate(job, payload):
    body = json.loads(payload)
    assert set(job) == {"role", "tree", "driver", "environment", "count", "inputs"}
    assert set(body) == {"files", "inputs", "environment", "driver"}
    assert digest(body["driver"]) == job["driver"]
    assert digest(body["environment"]) == job["environment"]
    assert digest(projects.tree(body["files"])) == job["tree"]
    assert digest(body["inputs"]) == job["inputs"]
    assert len(body["inputs"]) == job["count"]
    scale = 1 if "single" in body["files"].values() else 2
    return {
        "request": digest(job),
        "status": "observed",
        "outputs": [x * scale for x in body["inputs"]],
    }


def reject_before_dispatch(case):
    with pytest.raises(ValueError):
        run_external_project_checks(
            **case, execute=lambda *_: pytest.fail("dispatched")
        )


@pytest.mark.parametrize("field", ["driver", "image", "dependencies", "runner"])
def test_replaced_material_never_dispatched(tmp_path, field):
    case = make_case(tmp_path)
    if field == "driver":
        case["driver"] += " changed"
    else:
        case["environment"][field] = digest("substitution")
    reject_before_dispatch(case)


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"version": True},
        {"version": 1.0},
        {"image": "latest"},
        {"runner": None},
        {"dependencies": {}},
        {"language": "go"},
        {"driver": digest("other driver")},
        {"command": "unsupported"},
    ],
)
def test_manifest_requires_exact_version_and_commitments_even_if_pinned(
    tmp_path, change
):
    case = make_case(tmp_path)
    case["environment"].update(change)
    case["suite"]["environment"] = digest(case["environment"])
    reject_before_dispatch(case)


@pytest.mark.parametrize("change", ["image_only", "extra", "wrong_driver", "scope"])
def test_suite_requires_independent_pins_and_valid_scope(tmp_path, change):
    case = make_case(tmp_path)
    suite = case["suite"]
    if change == "image_only":
        suite["environment"] = case["environment"]["image"]
    elif change == "extra":
        suite["command"] = "unsupported"
    elif change == "wrong_driver":
        suite["driver"] = digest("another driver")
    else:
        suite["entry"] = "unknown.py"
    reject_before_dispatch(case)


@pytest.mark.parametrize(
    "change", ["starting", "references", "driver", "order", "expected", "missing"]
)
def test_invalid_operator_asset_blocks_all_jobs(tmp_path, change):
    case = make_case(tmp_path, defect=True)
    path = case["asset_path"]
    data = json.loads(path.read_bytes())
    if change == "starting":
        data["files"]["count.py"] = "different"
    elif change == "references":
        data["references"].reverse()
    elif change == "driver":
        data["driver"] = case["driver"]
    elif change == "order":
        data["tests"].reverse()
    elif change == "expected":
        data["tests"][0]["expected"] = 5
    else:
        data["tests"].pop()
    path.write_bytes(encode(data))
    reject_before_dispatch(case)


@pytest.mark.parametrize("language", ["python", "typescript", "go"])
def test_detached_driver_repair(tmp_path, language):
    case = make_case(tmp_path, language=language)
    suite, answer = case["suite"], case["answer"]
    seen = []

    def execute(job, payload):
        seen.append(job)
        return simulate(job, payload)

    runs = run_external_project_checks(**case, execute=execute)
    assert seen == project_requests(suite, answer)
    assert [r["outputs"] for r in runs] == [digest([2, 3]), digest([4, 6])]
    assert protected.replay(suite, answer, runs) == (1, "review_required")


def test_dependencies_larger_than_project_limit_stay_with_operator(tmp_path):
    case = make_case(tmp_path, faulty=False)
    block = b"." * 65536
    installed = sha256()
    for _ in range(projects.ASSET_LIMIT // len(block) + 1):
        installed.update(block)
    inventory = {"library": "sha256:" + installed.hexdigest()}
    case["environment"]["dependencies"] = digest(inventory)
    case["suite"]["environment"] = digest(case["environment"])

    def execute(job, payload):
        assert len(payload) < 1024
        assert json.loads(payload)["environment"]["dependencies"] == digest(inventory)
        return simulate(job, payload)

    runs = run_external_project_checks(**case, execute=execute)
    assert [r["role"] for r in runs] == ["before"]
    assert protected.replay(case["suite"], case["answer"], runs) == (
        1,
        "review_required",
    )


def test_edit_outside_approved_scope_only_runs_starter(tmp_path):
    case = make_case(tmp_path)
    case["answer"] = json.dumps({"edits": {"tests.py": "change"}})
    runs = run_external_project_checks(**case, execute=simulate)
    assert [r["role"] for r in runs] == ["before"]
    assert protected.replay(case["suite"], case["answer"], runs) == (
        0,
        "invalid_submission",
    )


def test_probe_compares_each_reference_and_checks_private_test(tmp_path):
    case = make_case(tmp_path, defect=True)
    runs = run_external_project_checks(**case, execute=simulate)
    assert [r["role"] for r in runs] == ["before", "reference", "alternate", "probe"]
    assert [r["outputs"] for r in runs] == list(map(digest, [[2, 3], [6], [6], [3]]))
    assert protected.replay(case["suite"], case["answer"], runs) == (
        1,
        "review_required",
    )

    def contradict(job, payload):
        result = simulate(job, payload)
        if job["role"] in ("reference", "alternate"):
            result["outputs"] = [7]
        return result

    with pytest.raises(ValueError, match="probe contradicts expected"):
        run_external_project_checks(**case, execute=contradict)


def test_nested_probe_checks_every_canonical_match(tmp_path):
    case = make_case(tmp_path, defect=True)
    probe = {"counts": [1]}
    # Python compares these inputs as equal, but their JSON types differ.
    inputs = [{"counts": [True]}, probe, probe]
    case["answer"] = json.dumps({**json.loads(case["answer"]), "probe": probe})
    asset = json.loads(case["asset_path"].read_bytes())

    def check(expected):
        asset["tests"] = [
            {"input": value, "expected": result}
            for value, result in zip(inputs, expected, strict=True)
        ]
        case["asset_path"].write_bytes(encode(asset))
        case["suite"].update(count=3, inputs=digest(inputs), expected=digest(expected))
        return run_external_project_checks(**case, execute=execute)

    def execute(job, payload):
        outputs = {
            "before": [0, 3, 3],
            "probe": [3],
            "reference": [6],
            "alternate": [6],
        }
        return {
            "request": digest(job),
            "status": "observed",
            "outputs": outputs[job["role"]],
        }

    runs = check([0, 6, 6])
    assert protected.replay(case["suite"], case["answer"], runs) == (
        1,
        "review_required",
    )
    with pytest.raises(ValueError, match="probe contradicts expected"):
        check([0, 6, 7])


@pytest.mark.parametrize(
    "status,outputs,decision",
    [
        ("observed", [4, 3], (0, "functional_failure")),
        ("invalid", None, (0, "invalid_submission")),
        ("interrupted", None, (None, "infrastructure")),
        ("infrastructure", None, (None, "infrastructure")),
    ],
)
def test_distinguish_unsuccessful_checks(tmp_path, status, outputs, decision):
    case = make_case(tmp_path)

    def execute(job, payload):
        result = simulate(job, payload)
        if job["role"] == "after":
            result.update(status=status, outputs=outputs)
        return result

    runs = run_external_project_checks(**case, execute=execute)
    assert runs[1]["status"] == status
    assert runs[1]["outputs"] == (None if outputs is None else digest(outputs))
    assert protected.replay(case["suite"], case["answer"], runs) == decision


@pytest.mark.parametrize(
    "change",
    [
        {"status": "passed"},
        {"status": "interrupted"},
        {"extra": "unsupported"},
        {"outputs": None},
        {"outputs": digest([2, 3])},
        {"outputs": [2]},
        {"outputs": [(2,), 3]},
        {"outputs": [{1: "non-string key"}, 3]},
        {"outputs": [float("nan"), 3]},
        {"outputs": [4, 6]},  # A faulty starting tree must actually fail.
    ],
)
def test_observations_must_be_complete_and_consistent(tmp_path, change):
    def execute(job, payload):
        return simulate(job, payload) | change

    with pytest.raises(ValueError):
        run_external_project_checks(**make_case(tmp_path), execute=execute)


def test_previous_job_cannot_be_replayed_by_adapter(tmp_path):
    case = make_case(tmp_path)
    before = project_requests(case["suite"], case["answer"])[0]

    def execute(job, payload):
        result = simulate(job, payload)
        job.update(before)
        result["request"] = digest(job)
        return result

    with pytest.raises(ValueError, match="request differs"):
        run_external_project_checks(**case, execute=execute)

"""A separately supplied project driver never enters the logical project tree."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from examples.workflow_review.projects.fixture import example
from invarlock import workflows
from invarlock.workflows import projects, protected, software
from invarlock.workflows.contracts import MIB, Doc, digest, encode

IMAGE = digest("local check image")
type Reject = Callable[[Doc, Doc, Doc, str], None]


def _fixture(
    language: str = "python", task: str = "repair"
) -> tuple[Doc, Doc, Doc, str]:
    rule, answer, asset, _ = example(language, task, True)
    main = next(k for k in asset["files"] if k.startswith("main."))
    asset["driver"] = asset["files"].pop(main)
    for ref in asset["references"]:
        assert ref.pop(main) == asset["driver"]
    suite = {
        k: rule[k]
        for k in ("task", "language", "faulty", "entry", "entry_lines", "editable")
    }
    suite.update(
        starting=projects.tree(asset["files"]),
        references=[digest(projects.tree(ref)) for ref in asset["references"]],
        environment=IMAGE,
        driver=digest(asset["driver"]),
        count=3,
        inputs=digest([-1, 0, 4]),
        expected=digest([1, 2, 6]),
    )
    return suite, answer, asset, main


def _run(tmp_path: Path, suite: Doc, answer: Doc, asset: Doc) -> list[Doc]:
    path = tmp_path / "operator.json"
    path.write_bytes(encode(asset))
    return workflows.run_project_checks(suite, json.dumps(answer), path, image=IMAGE)


@pytest.fixture
def reject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Reject:
    monkeypatch.setattr(
        software, "_run_project", lambda *_: pytest.fail("worker called")
    )

    def check(suite: Doc, answer: Doc, asset: Doc, reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            _run(tmp_path, suite, answer, asset)

    return check


def test_driver_commitment_is_required_before_any_call(reject: Reject) -> None:
    suite, answer, asset, _ = _fixture()
    asset["driver"] += "\n"
    reject(suite, answer, asset, "driver")
    del asset["driver"]
    reject(suite, answer, asset, "paths")


@pytest.mark.parametrize("text", [None, {"base64": "YWJj"}, "  ", "a\x00b"])
def test_a_matching_digest_alone_does_not_make_a_driver(
    text: object, reject: Reject
) -> None:
    suite, answer, asset, _ = _fixture()
    asset["driver"] = text
    suite["driver"] = digest(text)
    reject(suite, answer, asset, "driver")


@pytest.mark.parametrize("key", ["driver_name", "command"])
def test_asset_cannot_select_a_runner(key: str, reject: Reject) -> None:
    suite, answer, asset, _ = _fixture()
    reject(suite, answer, {**asset, key: "other.py"}, "fields")


def test_per_test_assets_do_not_accept_a_detached_driver() -> None:
    rule, _, asset, _ = example("python", "repair", True)
    asset["driver"] = asset["files"].pop("main.py")
    rule["starting"] = projects.tree(asset["files"])
    with pytest.raises(ValueError, match="fields"):
        projects.checked_asset(rule, asset)


@pytest.mark.parametrize("path", ["main.py", "Main.py", "main.py/x", "MAIN.PY/sub/x"])
def test_conflicting_start_even_when_authenticated(path: str, reject: Reject) -> None:
    suite, answer, asset, _ = _fixture()
    asset["files"][path] = asset["driver"]
    suite["starting"] = projects.tree(asset["files"])
    reject(suite, answer, asset, "driver|paths")


@pytest.mark.parametrize("path", ["main.go", "go.mod"])
def test_protected_paths_never_editable(path: str, reject: Reject) -> None:
    suite, answer, asset, _ = _fixture("go")
    suite["editable"].append(path)
    reject(suite, answer, asset, "scope")


def test_go_requires_its_module_in_the_starting_tree(reject: Reject) -> None:
    suite, answer, asset, _ = _fixture("go")
    del asset["files"]["go.mod"]
    suite["starting"] = projects.tree(asset["files"])
    reject(suite, answer, asset, "paths")


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("path", ["main.go", "MAIN.go", "go.mod"])
def test_authenticated_references_cannot_replace_protected_files(
    index: int, path: str, reject: Reject
) -> None:
    suite, answer, asset, _ = _fixture("go", "defect")
    ref = asset["references"][index]
    ref[path] = "different\n"
    suite["references"][index] = digest(projects.tree(ref))
    reject(suite, answer, asset, "protected project files changed")


def test_worker_limits_include_the_driver(
    reject: Reject, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite, answer, asset, _ = _fixture()
    files = asset["files"]
    files.update({f"data/{i}": "" for i in range(4096 - len(files))})
    suite["starting"] = projects.tree(files)
    reject(suite, answer, asset, "too many project files")

    suite, answer, asset, _ = _fixture()
    logical = encode({"files": asset["files"], "inputs": [-1, 0, 4]})
    monkeypatch.setattr(projects, "_PROGRAM_LIMIT", len(logical) + 2 * MIB)
    reject(suite, answer, asset, "payload too large")


def test_harness_cannot_label_a_partial_vector_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite, answer, asset, _ = _fixture()
    monkeypatch.setattr(projects, "invoke", lambda *_: ("observed", [1]))
    with pytest.raises(ValueError, match="output count"):
        _run(tmp_path, suite, answer, asset)


@pytest.mark.parametrize("language", ["python", "typescript", "go"])
@pytest.mark.parametrize("task", ["repair", "defect"])
def test_driver_in_every_invocation_but_no_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, task: str
) -> None:
    suite, answer, asset, main = _fixture(language, task)
    if task == "repair":
        sibling = suite["editable"][1]
        answer["edits"][sibling] = asset["files"][sibling] + "\n"
    text = json.dumps(answer)
    jobs = protected.requests(suite, text)
    calls: list[Doc] = []

    def execute(image: str, lang: str, payload: bytes) -> tuple[str, bytes]:
        job = jobs[len(calls)]
        data = json.loads(payload)
        assert (image, lang) == (IMAGE, language)
        assert set(data) == {"files", "inputs"}
        assert digest(data["inputs"]) == job["inputs"]
        assert data["files"].pop(main) == asset["driver"]
        assert digest(projects.tree(data["files"])) == job["tree"]
        calls.append(data["files"])
        wrong = job["role"] in ("before", "probe")
        return "observed", encode(
            [3 if wrong and x == 0 else x + 2 for x in data["inputs"]]
        )

    monkeypatch.setattr(software, "_run_project", execute)
    runs = _run(tmp_path, suite, answer, asset)
    start = asset["files"]
    if task == "repair":
        assert calls == [start, start | answer["edits"]]
    else:
        assert calls == [start, *asset["references"], start]
    assert [{k: r[k] for k in jobs[0]} for r in runs] == jobs
    assert all(r["driver"] == digest(asset["driver"]) for r in runs)
    assert protected.replay(suite, text, runs) == (1, "review_required")
    runs[-1]["driver"] = digest("substituted")
    with pytest.raises(ValueError, match="unbound"):
        protected.replay(suite, text, runs)

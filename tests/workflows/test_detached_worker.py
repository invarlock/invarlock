"""Exercise operator-held drivers through the public project worker entry point."""

import json
import os
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from invarlock import workflows
from invarlock.workflows import projects, protected, software
from invarlock.workflows.contracts import Doc, digest, encode

# Whole boxes of four, including the last partially filled box.
INPUTS = [5, 0, 4, 1, 8]
FAULT = [1, 0, 1, 0, 2]
EXPECTED = [2, 0, 1, 1, 2]
SOURCES = {
    "python": (
        "py",
        "def boxes(n):\n    return n // 4\n",
        "def boxes(n):\n    return (n + 3) // 4\n",
        "import json, sys\n"
        "from boxes import boxes\n"
        "print(json.dumps([boxes(n) for n in json.load(sys.stdin)]))\n",
    ),
    "typescript": (
        "ts",
        "export function boxes(n: number) { return Math.floor(n / 4); }\n",
        "export function boxes(n: number) { return Math.ceil(n / 4); }\n",
        'import { readFileSync } from "node:fs";\n'
        'import { boxes } from "./boxes.ts";\n'
        'console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(boxes)));\n',
    ),
    "go": (
        "go",
        "package main\nfunc boxes(n int) int { return n / 4 }\n",
        "package main\nfunc boxes(n int) int { return (n + 3) / 4 }\n",
        """package main
import (
    "encoding/json"
    "os"
)
func main() {
    var items []int
    if err := json.NewDecoder(os.Stdin).Decode(&items); err != nil { panic(err) }
    for i, n := range items { items[i] = boxes(n) }
    if err := json.NewEncoder(os.Stdout).Encode(items); err != nil { panic(err) }
}
""",
    ),
}
CASES = [(language, True) for language in SOURCES] + [("python", False)]


def _case(language: str, faulty: bool, image: str) -> tuple[Doc, Doc, str]:
    extension, broken, fixed, driver = SOURCES[language]
    entry = f"boxes.{extension}"
    files = {entry: broken if faulty else fixed}
    if language == "go":
        files["go.mod"] = "module boxes\ngo 1.22\n"
    asset = {
        "files": files,
        "driver": driver,
        "tests": [
            {"input": x, "expected": y} for x, y in zip(INPUTS, EXPECTED, strict=True)
        ],
        "references": [],
    }
    suite = {
        "task": "repair",
        "language": language,
        "faulty": faulty,
        "entry": entry,
        "entry_lines": len(files[entry].splitlines()),
        "editable": [entry],
        "starting": projects.tree(files),
        "references": [],
        "environment": image,
        "driver": digest(driver),
        "count": len(INPUTS),
        "inputs": digest(INPUTS),
        "expected": digest(EXPECTED),
    }
    answer = (
        {"edits": {entry: fixed}}
        if faulty
        else {
            "edits": {},
            "explanation": "A partial group needs another box. Full groups of four need no extra box.",
        }
    )
    return suite, asset, json.dumps(answer)


def _check(path: Path, image: str, suite: Doc, asset: Doc, answer: str) -> None:
    path.write_bytes(encode(asset))
    runs = workflows.run_project_checks(suite, answer, path, image=image)
    jobs = workflows.project_requests(suite, answer)
    assert [job["role"] for job in jobs] == (
        ["before", "after"] if suite["faulty"] else ["before"]
    )
    assert jobs[0]["tree"] == digest(suite["starting"])
    assert all(job["driver"] == digest(asset["driver"]) for job in jobs)
    vectors = [FAULT, EXPECTED] if suite["faulty"] else [EXPECTED]
    assert runs == [
        {**job, "status": "observed", "outputs": digest(values)}
        for job, values in zip(jobs, vectors, strict=True)
    ]
    assert protected.replay(suite, answer, runs) == (1, "review_required")


@pytest.mark.parametrize(("language", "faulty"), CASES)
def test_detached_worker_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, faulty: bool
) -> None:
    image = digest("offline test image")
    suite, asset, answer = _case(language, faulty, image)
    extension, _, fixed, driver = SOURCES[language]
    trees = [asset["files"]]
    if faulty:
        trees.append({**asset["files"], suite["entry"]: fixed})
    vectors = [FAULT, EXPECTED] if faulty else [EXPECTED]
    execute = Mock(side_effect=[("observed", encode(v)) for v in vectors])
    monkeypatch.setattr(software, "_run_project", execute)
    _check(tmp_path / "operator.json", image, suite, asset, answer)
    assert execute.call_args_list == [
        call(
            image,
            language,
            encode({"files": {**tree, f"main.{extension}": driver}, "inputs": INPUTS}),
        )
        for tree in trees
    ]


def test_answer_cannot_replace_the_detached_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = digest("offline test image")
    suite, asset, _ = _case("python", True, image)
    answer = json.dumps({"edits": {"main.py": asset["driver"] + "\n"}})
    path = tmp_path / "operator.json"
    path.write_bytes(encode(asset))
    execute = Mock(return_value=("observed", encode(FAULT)))
    monkeypatch.setattr(software, "_run_project", execute)
    runs = workflows.run_project_checks(suite, answer, path, image=image)
    execute.assert_called_once()
    assert json.loads(execute.call_args.args[2])["files"]["main.py"] == asset["driver"]
    assert protected.replay(suite, answer, runs) == (0, "invalid_submission")


@pytest.mark.manual
@pytest.mark.parametrize(("language", "faulty"), CASES)
def test_real_detached_project_worker(
    tmp_path: Path, language: str, faulty: bool
) -> None:
    """Use a locally approved workflow-checks image with a Linux Docker engine."""
    image = os.environ.get("INVARLOCK_PROJECT_IMAGE")
    if not image:
        pytest.skip("requires a locally approved project runner")
    _check(tmp_path / "operator.json", image, *_case(language, faulty, image))

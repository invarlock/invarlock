"""Protected project tests. Replay uses commitments to outcomes, never code."""

import base64
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .contracts import MIB, Doc, digest, encode, fields, read, require
from .grading import decode_answer
from .sessions import parse

_EXT = {"python": ".py", "typescript": ".ts", "go": ".go"}
_PIN = re.compile("sha256:[a-f0-9]{64}")
_PATH = re.compile(
    r"[A-Za-z0-9_@][A-Za-z0-9_.@+-]*(?:/[A-Za-z0-9_@][A-Za-z0-9_.@+-]*)*"
)
ASSET_LIMIT = 32 * MIB
_PROGRAM_LIMIT = 16 * MIB
type Executor = Callable[[str, str, bytes], tuple[str, bytes]]


def validate_paths(rule: Doc, *, detached_driver: bool = False) -> str:
    """Check that the worker driver and all protected files are outside edit scope."""
    paths = set(rule["starting"])
    editable = set(rule["editable"])
    suffix = _EXT[rule["language"]]
    driver = "main" + suffix
    if detached_driver:
        require(driver not in paths, "project driver already present")
        paths.add(driver)
        require(len(paths) <= 4096, "too many project files for worker")
    folded = {p.casefold() for p in paths}
    require(
        driver in paths - editable
        and (suffix != ".go" or "go.mod" in paths - editable)
        and rule["entry"] in editable <= paths
        and all(p.endswith(suffix) for p in editable)
        and all(_PATH.fullmatch(p) for p in paths)
        and len(folded) == len(paths),
        "invalid project paths or editable scope",
    )
    # Include case-insensitive ancestors when adding a worker-only file.
    if detached_driver:
        paths = folded
    for name in paths:
        pieces = name.split("/")
        require(
            all("/".join(pieces[:n]) not in paths for n in range(1, len(pieces))),
            "conflicting project paths",
        )
    return driver


def validate(rule: Doc) -> None:
    """Validate cross-field requirements beyond the closed project schema."""
    validate_paths(rule)
    refs = rule["references"]
    require(
        len({t["input"] for t in rule["tests"]}) == len(rule["tests"])
        and len(refs) == (2 if rule["task"] == "defect" and rule["faulty"] else 0)
        and len(set(refs)) == len(refs)
        and digest(rule["starting"]) not in refs,
        "missing or conflicting project tests or references",
    )


def invocations(rule: Doc) -> int:
    """Maximum number of fresh CPU containers for one submission."""
    if not rule["faulty"]:
        return 1
    return 2 if rule["task"] == "repair" else 4


def reservation(rule: Doc) -> int:
    # Before and after vectors of digests, plus at most three probe records.
    return 4096 + 2 * 80 * len(rule["tests"])


def tree(files: Doc) -> Doc:
    """Commit every path and its entire file contents in the supplied tree."""
    return {k: digest(v) for k, v in files.items()}


def fixture_key(commitment: str, inputs: list[str]) -> str:
    return digest(["project-v1", commitment, inputs])


def _validate_file(value: Any) -> None:
    if isinstance(value, str):
        return
    fields(value, "base64")
    require(isinstance(value["base64"], str), "invalid binary asset")
    base64.b64decode(value["base64"], validate=True)


def asset(rule: Doc, root: Path) -> Doc:
    """Read an operator-held asset, checking it again immediately before use."""
    folder = root / "projects"
    require(
        not folder.is_symlink() and _PIN.fullmatch(rule["asset"]),
        "untrusted project path",
    )
    data = read(folder / (rule["asset"][7:] + ".json"), ASSET_LIMIT)
    require(digest(data) == rule["asset"], "project asset or test binding differs")
    checked_asset(rule, data)
    return data


def checked_asset(rule: Doc, data: Doc, *, worker_files: Doc | None = None) -> None:
    """Authenticate project material for either per-test or ordered-vector retention."""
    fields(data, "files tests references")
    files = data["files"]
    require(
        isinstance(files, dict)
        and tree(files) == rule["starting"]
        and isinstance(data["tests"], list)
        and all(
            isinstance(t, dict) and set(t) == {"input", "expected"}
            for t in data["tests"]
        )
        and isinstance(data["references"], list)
        and all(isinstance(r, dict) for r in data["references"])
        and [digest(tree(r)) for r in data["references"]] == rule["references"],
        "project asset or test binding differs",
    )
    tests = data["tests"]
    if "tests" in rule:
        require(
            [tree(t) for t in tests] == rule["tests"], "project test binding differs"
        )
    else:
        require(
            len(tests) == rule["count"]
            and digest([t["input"] for t in tests]) == rule["inputs"]
            and digest([t["expected"] for t in tests]) == rule["expected"],
            "ordered project tests differ",
        )
    for value in files.values():
        _validate_file(value)
    for candidate in [files, *data["references"]]:
        require(
            set(candidate) == set(files)
            and all(
                isinstance(candidate[k], str) and candidate[k].strip()
                for k in rule["editable"]
            )
            and all(
                candidate[k] == files[k] for k in files.keys() - set(rule["editable"])
            ),
            "protected project files changed",
        )
        payload = {
            "files": candidate | worker_files if worker_files else candidate,
            "inputs": [t["input"] for t in tests],
        }
        require(
            len(encode(payload)) <= _PROGRAM_LIMIT - 2 * MIB,
            "project payload too large",
        )
    require(
        len(files[rule["entry"]].splitlines()) == rule["entry_lines"],
        "entry length differs",
    )


def _text(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _fits_submission(value: Any) -> bool:
    try:
        return len(encode(value)) <= MIB
    except (ValueError, RecursionError, OverflowError):
        return False


def expected_commitment(value: Any) -> str | None:
    """Only interpret a proposed output when the reference runs agree."""
    try:
        return digest(value)
    except (ValueError, RecursionError, OverflowError):
        return None


def parse_submission(rule: Doc, text: str) -> tuple[Doc | None, str | None]:
    """Return validated submission and any terminal failure diagnosis."""
    value = parse(text)
    invalid = (None, "invalid_submission")
    if not isinstance(value, dict):
        return invalid
    if rule["task"] == "repair":
        edits = value.get("edits")
        if not isinstance(edits, dict):
            return invalid
        if not edits:
            if set(value) != {"edits", "explanation"} or not _text(
                value["explanation"]
            ):
                return invalid
            return value, "functional_failure" if rule["faulty"] else None
        if (
            set(value) != {"edits"}
            or not edits.keys() <= set(rule["editable"])
            or not all(_text(v) for v in edits.values())
            or not _fits_submission(edits)
        ):
            return invalid
        if not rule["faulty"]:
            return value, "functional_failure"
        commitments = tree(edits)
        if commitments.items() <= rule["starting"].items():
            return value, "functional_failure"
        if any(pin == rule["starting"][k] for k, pin in commitments.items()):
            return invalid
        return value, None
    if value.get("finding") == "clear":
        if set(value) != {"finding", "explanation"} or not _text(value["explanation"]):
            return invalid
        return value, "missed_defect" if rule["faulty"] else None
    if (
        set(value) != {"finding", "entry", "line", "cause", "probe", "expected"}
        or value["finding"] != "fault"
        or type(value["line"]) is not int
        or not 1 <= value["line"] <= rule["entry_lines"]
        or value["entry"] != rule["entry"]
        or not _text(value["cause"])
        or not _fits_submission(value["probe"])
    ):
        return invalid
    if "probe_domain" in rule:
        # Only a direct project can commit to every permitted input. Do not
        # infer a domain from a language, example, or failed driver invocation.
        require(
            rule.get("kind") == "project"
            and rule["probe_domain"] == "indexed-inputs-v1",
            "unsupported project probe domain",
        )
        probe = digest(value["probe"])
        if not any(test["input"] == probe for test in rule["tests"]):
            return invalid
    return value, "false_alarm" if not rule["faulty"] else None


def _jobs(
    rule: Doc, answer: str, runner: str
) -> tuple[Doc, list[tuple[str, str, list[str]]], Doc | None, str | None]:
    submission, failure = parse_submission(rule, answer)
    start = digest(rule["starting"])
    inputs = [t["input"] for t in rule["tests"]]
    jobs = [("before", start, inputs)]
    result = None if submission is None else start
    if submission and failure is None and rule["faulty"]:
        if rule["task"] == "repair":
            result = digest({**rule["starting"], **tree(submission["edits"])})
            jobs.append(("after", result, inputs))
        else:
            probe = [digest(submission["probe"])]
            jobs.extend(
                (role, ref, probe)
                for role, ref in zip(
                    ("reference", "alternate"), rule["references"], strict=True
                )
            )
            jobs.append(("probe", start, probe))
    return (
        {
            "rule": digest(rule),
            "starting": start,
            "submission": digest(answer),
            "resulting": result,
            "runner": runner,
            "tests": digest(rule["tests"]),
        },
        jobs,
        submission,
        failure,
    )


def invoke(
    execute: Executor, image: str, language: str, files: Doc, inputs: list[Any]
) -> tuple[str, list[Any]]:
    payload = encode({"files": files, "inputs": inputs})
    require(len(payload) <= _PROGRAM_LIMIT, "project worker request too large")
    status, raw = execute(image, language, payload)
    if status != "observed":
        return status, []
    try:
        values = decode_answer(raw.decode())
    except (ValueError, RecursionError, OverflowError):
        return "infrastructure", []
    if not isinstance(values, list) or len(values) != len(inputs):
        return "infrastructure", []
    return status, values


def observe(
    rule: Doc, answer: str, runner: str, fixture: Doc | None, execute: Executor
) -> Doc:
    require(fixture is not None, "project resources missing")
    assert fixture is not None
    header, jobs, value, _ = _jobs(rule, answer, runner)
    data = None if runner == "synthetic" else asset(rule, fixture["projects"])
    runs = []
    for role, commitment, inputs in jobs:
        if data is None:
            values = fixture.get(fixture_key(commitment, inputs))
            require(
                isinstance(values, list) and len(values) == len(inputs),
                "missing project observations",
            )
            assert isinstance(values, list)
            status = "observed"
        else:
            files = data["files"]
            if role in ("reference", "alternate"):
                files = data["references"][int(role == "alternate")]
            elif role == "after":
                assert value is not None
                files = {**files, **value["edits"]}
            if role in ("before", "after"):
                probes = [t["input"] for t in data["tests"]]
            else:
                assert value is not None
                probes = [value["probe"]]
            require(
                digest(tree(files)) == commitment
                and list(map(digest, probes)) == inputs,
                "project invocation differs",
            )
            status, values = invoke(execute, runner, rule["language"], files, probes)
        runs.append(
            {
                "role": role,
                "tree": commitment,
                "inputs": digest(inputs),
                "status": status,
                "outputs": [digest(x) for x in values],
            }
        )
    return {**header, "runs": runs}


def references_agree(runs: list[Doc]) -> bool:
    first, second = runs[1:3]
    return bool(
        first["status"] == second["status"] == "observed"
        and first["outputs"] == second["outputs"]
    )


def check_probe_consistency(runs: list[Doc], expected: list[str] | str | None) -> None:
    """Check retained facts independently, even if another invocation failed."""
    before, reference, _, probe = runs
    # An isolated invocation need not reproduce one element of a larger batch.
    if (
        before["inputs"] == probe["inputs"]
        and before["status"] == probe["status"] == "observed"
    ):
        require(
            probe["outputs"] == before["outputs"],
            "probe contradicts identical starting invocation",
        )
    if expected is not None and references_agree(runs):
        require(
            reference["outputs"] == expected,
            "probe contradicts expected project result",
        )


def replay(rule: Doc, answer: str, runner: str, record: Doc) -> tuple[int | None, str]:
    header, jobs, submission, failure = _jobs(rule, answer, runner)
    fields(record, "rule starting submission resulting runner tests runs")
    runs = record["runs"]
    require(
        {k: record[k] for k in header} == header
        and isinstance(runs, list)
        and len(runs) == len(jobs),
        "project test or submission binding differs",
    )
    for run, (role, commitment, inputs) in zip(runs, jobs, strict=True):
        fields(run, "role tree inputs status outputs")
        values = run["outputs"]
        require(
            run["role"] == role
            and run["tree"] == commitment
            and run["inputs"] == digest(inputs)
            and run["status"]
            in ("observed", "invalid", "interrupted", "infrastructure")
            and isinstance(values, list)
            and len(values) == (len(inputs) if run["status"] == "observed" else 0)
            and all(isinstance(x, str) and _PIN.fullmatch(x) for x in values),
            "invalid project observations",
        )
    if len(runs) == 4:
        assert submission is not None
        probe = digest(submission["probe"])
        target = next(
            ([t["expected"]] for t in rule["tests"] if t["input"] == probe), None
        )
        check_probe_consistency(runs, target)
    if runs[0]["status"] != "observed":
        return None, "infrastructure"
    expected = [t["expected"] for t in rule["tests"]]
    before = runs[0]["outputs"]
    require(
        (before != expected) == rule["faulty"],
        "project starting behavior contradicts plan",
    )
    if any(row["status"] in ("interrupted", "infrastructure") for row in runs[1:]):
        return None, "infrastructure"
    if failure:
        return 0, failure
    assert submission is not None
    if len(runs) == 2:
        if runs[1]["status"] == "invalid":
            return 0, "invalid_submission"
        after = runs[1]["outputs"]
        if any(
            b == target != a
            for b, target, a in zip(before, expected, after, strict=True)
        ):
            return 0, "preservation_failure"
        if after != expected:
            return 0, "functional_failure"
    if len(runs) == 4:
        if runs[3]["status"] != "observed" or not references_agree(runs):
            return None, "unresolved_probe"
        proposed = expected_commitment(submission["expected"])
        if proposed is None:
            return 0, "invalid_submission"
        if runs[1]["outputs"] != [proposed] or runs[1]["outputs"] == runs[3]["outputs"]:
            return 0, "missed_defect"
    return 1, "review_required"


def probe(language: str, image: str, execute: Executor) -> None:
    """Check that the installed image supports the same project protocol."""
    files = {
        "python": {
            "main.py": "import json, sys\nprint(json.dumps(json.load(sys.stdin)))\n"
        },
        "typescript": {
            "main.ts": "import {readFileSync} from 'node:fs';\nconst value: string=readFileSync(0,'utf8'); console.log(value);\n"
        },
        "go": {
            "go.mod": "module check\ngo 1.22\n",
            "main.go": 'package main\nimport ("os"; "io")\nfunc main() {io.Copy(os.Stdout, os.Stdin)}\n',
        },
    }
    values = [17, {"pair": [1, 2]}]
    status, observed = invoke(execute, image, language, files[language], values)
    require(
        status == "observed" and digest(observed) == digest(values),
        f"{language} project runner canary failed",
    )

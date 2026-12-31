"""Offline CPU checks for functions and projects. Test oracles stay on the host."""

import shutil
import subprocess
import uuid
from pathlib import Path

from invarlock._bounded_subprocess import communicate_bounded, kill_process_group

from . import projects
from .contracts import (
    FUNCTION_BYTES,
    MIB,
    Doc,
    cases,
    digest,
    fields,
    function_payload,
    read,
    require,
)
from .sessions import parse


def fixture(plan: Doc, root: Path) -> Doc:
    data = read(root / "checks.json")
    require(digest(data) == plan.get("checks_artifact"), "unapproved software fixture")
    return data


def project_resources(plan: Doc, root: Path) -> Doc | None:
    if any(v["grade"]["kind"] == "project" for _, _, _, v in cases(plan)):
        return {"projects": root}
    return None


def preflight(plan: Doc, root: Path) -> Doc | None:
    runner = plan["runner"]
    if not runner:
        return None
    rules = [
        v["grade"]
        for _, _, _, v in cases(plan)
        if v["grade"]["kind"] in ("repair", "defect", "project")
    ]
    languages = sorted({rule["language"] for rule in rules})
    project_rules = [r for r in rules if r["kind"] == "project"]
    functions = [r for r in rules if r["kind"] != "project"]
    if runner == "synthetic":
        fixture(plan, root)
    else:
        for rule in functions:
            function_payload(rule["starting"])
        for rule in project_rules:
            projects.asset(rule, root)
        for language in sorted({r["language"] for r in project_rules}):
            projects.probe(language, runner, _run_project)
        probes = {
            "go": "func solve(x int) int { return x+1 }",
            "python": "def solve(x): return x+1",
            "typescript": "function solve(x: number): number { return x+1 }",
        }
        for language in sorted({r["language"] for r in functions}):
            require(
                _run(runner, language, probes[language], 17)
                == {"status": "observed", "value": 18},
                f"{language} function runner canary failed",
            )
    return {
        "image": runner if runner != "synthetic" else None,
        "synthetic": runner == "synthetic",
        "languages": languages,
        "planned_submissions": 2 * len(rules),
        "maximum_invocations": sum(
            2 * len(r["tests"]) * (2 if r["kind"] == "repair" else 1) for r in functions
        )
        + 2 * sum(projects.invocations(r) for r in project_rules),
        "deadline_per_invocation_seconds": 45 if runner != "synthetic" else None,
    }


def submission(rule: Doc, answer: str) -> str | None:
    return _submission(rule, parse(answer))


def _submission(rule: Doc, value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    if rule["kind"] == "defect":
        if (
            set(value) != {"fault", "reason", "example"}
            or type(value["fault"]) is not bool
            or not isinstance(value["reason"], str)
            or not value["reason"].strip()
        ):
            return None
        if (value["fault"] and type(value["example"]) is not int) or (
            not value["fault"] and value["example"] is not None
        ):
            return None
        return str(rule["starting"])
    if (
        set(value) != {"source", "reason"}
        or not isinstance(value["reason"], str)
        or not value["reason"].strip()
    ):
        return None
    source = value["source"]
    if source is None:
        return str(rule["starting"])
    if not isinstance(source, str):
        return None
    try:
        return source if 0 < len(source.encode()) <= FUNCTION_BYTES else None
    except UnicodeEncodeError:
        # The answer itself can be ASCII JSON with a lone surrogate escape.
        return None


def _isolated(
    image: str, language: str, payload: bytes, *, x: int | None = None
) -> tuple[str, bytes]:
    engine = shutil.which("docker")
    if not engine:
        raise ValueError("isolated software worker unavailable")
    name = "check-" + uuid.uuid4().hex
    command = [
        engine,
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user=65532:65532",
        "--security-opt=no-new-privileges",
        "--cap-drop=ALL",
        "--pids-limit=96",
        "--memory=768m",
        "--memory-swap=768m",
        "--cpus=1",
        "--tmpfs=/tmp:rw,noexec,nodev,nosuid,size=256m,mode=1777",
        # Only the compiler output needs an executable filesystem.
        *(
            [
                "--tmpfs=/run/function:rw,exec,nodev,nosuid,size=32m,mode=0700,uid=65532,gid=65532"
            ]
            if language == "go"
            else []
        ),
        "--workdir=/tmp",
        "--name",
        name,
        "--entrypoint=/usr/local/bin/python",
        image,
        "-I",
        *(
            ["/runner.py", language, str(x)]
            if x is not None
            else ["/project.py", language]
        ),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    code: int | None = None
    try:
        code, out, _ = communicate_bounded(
            process,
            input_bytes=payload,
            timeout_seconds=45,
            stdout_limit=8192 if x is not None else 4 * MIB,
            stderr_limit=8192,
            error_type=TimeoutError,
            timeout_label="test deadline",
            output_label="test output",
            pipes_message="test pipes",
            terminate=kill_process_group,
        )
    except TimeoutError:
        return "interrupted", b""
    finally:
        # A terminated client cannot confirm that --rm ran in the daemon.
        if code is None or code < 0:
            subprocess.run(
                [engine, "rm", "-f", name], capture_output=True, timeout=15, check=False
            )
    if code == 43:
        return "interrupted", b""
    if code == 42:
        return "invalid", b""
    if code:
        if x is None:
            return "infrastructure", b""
        raise ValueError("isolated worker infrastructure failure")
    return "observed", out


def _run_project(image: str, language: str, payload: bytes) -> tuple[str, bytes]:
    return _isolated(image, language, payload)


def _run(image: str, language: str, source: str, x: int) -> Doc:
    status, out = _isolated(image, language, function_payload(source), x=x)
    if status != "observed":
        return {"status": status, "value": None}
    result = parse(out.decode("utf-8", errors="replace").strip())
    if type(result) is not int:
        return {"status": "invalid", "value": None}
    return {"status": "observed", "value": result}


def observe(rule: Doc, answer: str, runner: str, fixture: Doc | None) -> Doc:
    if rule["kind"] == "project":
        return projects.observe(rule, answer, runner, fixture, _run_project)
    source = submission(rule, answer)

    def run(code: str, x: int) -> Doc:
        if runner == "synthetic":
            require(fixture is not None, "missing simulated software observations")
            assert fixture is not None
            values: Doc = fixture[digest([rule["language"], code])]
            return {"status": "observed", "value": values[str(x)]}
        return _run(runner, rule["language"], code, x)

    before = [run(rule["starting"], x) for x, _ in rule["tests"]]
    after = (
        []
        if source is None
        else before
        if source == rule["starting"]
        else [run(source, x) for x, _ in rule["tests"]]
    )
    return {
        "starting": digest(rule["starting"]),
        "submission": digest(answer),
        "resulting": digest(source),
        "tests": digest(rule["tests"]),
        "runner": runner,
        "before": before,
        "after": after,
    }


def replay(rule: Doc, answer: str, runner: str, record: Doc) -> tuple[int | None, str]:
    if rule["kind"] == "project":
        return projects.replay(rule, answer, runner, record)
    if runner != "synthetic":
        function_payload(rule["starting"], replay=True)
    fields(record, "starting submission resulting tests runner before after")
    value = parse(answer)
    source = _submission(rule, value)
    require(
        record["starting"] == digest(rule["starting"])
        and record["submission"] == digest(answer)
        and record["resulting"] == digest(source)
        and record["runner"] == runner
        and record["tests"] == digest(rule["tests"]),
        "test or submission binding differs",
    )
    before, after = record["before"], record["after"]
    require(
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(rule["tests"])
        and len(after) == (0 if source is None else len(before)),
        "missing or additional checks",
    )
    require(
        source != rule["starting"] or before == after,
        "unchanged submission changed observations",
    )
    for item in before + after:
        fields(item, "status value")
        require(
            (item["status"] == "observed" and type(item["value"]) is int)
            or (item["status"] in ("invalid", "interrupted") and item["value"] is None),
            "invalid observation",
        )
    partial = any(r["status"] != "observed" for r in before)
    failed = [
        x
        for (x, y), r in zip(rule["tests"], before, strict=True)
        if r["status"] == "observed" and y != r["value"]
    ]
    # One observed failure disproves a clean fixture. Only a complete set
    # of passing checks can disprove a declared fault.
    require(
        (bool(failed) or partial) if rule["faulty"] else not failed,
        "fixture contradicts pinned starting behavior",
    )
    if partial or any(r["status"] == "interrupted" for r in after):
        return None, "infrastructure"
    if source is None or any(r["status"] == "invalid" for r in after):
        return 0, "invalid_submission"
    if rule["kind"] == "defect":
        if not failed and value["fault"]:
            return 0, "false_alarm"
        if bool(failed) != value["fault"] or (
            failed and value["example"] not in failed
        ):
            return 0, "missed_defect"
    elif (not failed and source != rule["starting"]) or any(
        y != r["value"] for (_, y), r in zip(rule["tests"], after, strict=True)
    ):
        return 0, "functional_failure"
    return 1, "passed"

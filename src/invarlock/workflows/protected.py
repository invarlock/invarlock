"""Offline replay of ordered tests from a separately trusted project harness.

A vector digest commits to every result in input order. It supports exact
all-tests equality, not individual failure localization. No runner is loaded
or selected by the reader.
"""

import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from .contracts import Doc, _schema, digest, encode, fields, require
from .projects import (
    check_probe_consistency,
    expected_commitment,
    parse_submission,
    references_agree,
    tree,
)


def validate(suite: Doc) -> None:
    paths = set(suite["starting"])
    approved = set(suite["editable"])
    require(
        suite["entry"] in approved <= paths
        and len({k.casefold() for k in paths}) == len(paths),
        "invalid editable scope",
    )
    for name in paths:
        path = PurePosixPath(name)
        require(
            not path.is_absolute()
            and bool(path.parts)
            and str(path) == name
            and ".." not in path.parts
            and name.isprintable()
            and "\\" not in name
            and ":" not in name
            and all(str(parent) not in paths for parent in path.parents),
            "invalid project member",
        )
    refs = suite["references"]
    require(
        len(refs) == (2 if suite["task"] == "defect" and suite["faulty"] else 0)
        and len(set(refs)) == len(refs)
        and digest(suite["starting"]) not in refs,
        "invalid protected references",
    )


def _validate_request(suite: Doc, answer: str) -> None:
    # Public callers may supply a suite separately from a validated plan.
    validator = _schema().evolve(schema={"$ref": "#/$defs/protected_suite"})
    require(validator.is_valid(suite), "unapproved protected suite")
    require(isinstance(answer, str), "missing project answer")


def requests(suite: Doc, answer: str) -> list[Doc]:
    """Return the exact ordered invocations a trusted external harness must cover."""
    _validate_request(suite, answer)
    return _prepare(suite, answer)[0]


def _prepare(suite: Doc, answer: str) -> tuple[list[Doc], Doc | None, str | None]:
    # Share only within one invocation. Replay re-derives everything from the answer.
    validate(suite)
    candidate, failure = parse_submission(suite, answer)
    start = digest(suite["starting"])
    base = {k: suite[k] for k in ("environment", "driver", "count", "inputs")}
    jobs = [{**base, "role": "before", "tree": start}]
    if failure or not suite["faulty"]:
        return jobs, candidate, failure
    assert candidate is not None
    if suite["task"] == "repair":
        resulting = digest({**suite["starting"], **tree(candidate["edits"])})
        jobs.append({**base, "role": "after", "tree": resulting})
    else:
        probe = {**base, "count": 1, "inputs": digest([candidate["probe"]])}
        for role, identity in zip(
            ("reference", "alternate", "probe"),
            [*suite["references"], start],
            strict=True,
        ):
            jobs.append({**probe, "role": role, "tree": identity})
    return jobs, candidate, failure


def run_project_checks(
    suite: Doc, answer: str, asset_path: Path, *, image: str
) -> list[Doc]:
    """Execute ordered checks on the fixed isolated worker. Never called by a reader.

    The operator supplies their own image ID and asset, separately from any export.
    The asset either includes the fixed main file in every tree or holds its
    exact text separately in ``driver``. The latter is added only to worker
    requests. No expected outputs go to the worker.
    """
    from . import projects, software
    from .contracts import read

    _validate_request(suite, answer)
    require(
        isinstance(image, str)
        and re.fullmatch("sha256:[a-f0-9]{64}", image)
        and suite["environment"] == image,
        "unapproved project image",
    )
    data = read(asset_path, projects.ASSET_LIMIT)
    driver = projects.validate_paths(suite, detached_driver="driver" in data)
    extra: Doc = {}
    if "driver" in data:
        source = data.pop("driver")
        require(
            isinstance(source, str)
            and bool(source.strip())
            and "\x00" not in source
            and digest(source) == suite["driver"],
            "project driver differs",
        )
        extra[driver] = source
    else:
        require(suite["starting"][driver] == suite["driver"], "project driver differs")
    projects.checked_asset(suite, data, worker_files=extra)

    def invoke(job: Doc, files: Doc, probes: list[Any]) -> tuple[str, list[Any]]:
        require(files.keys().isdisjoint(extra), "project driver already present")
        return projects.invoke(
            software._run_project, image, suite["language"], files | extra, probes
        )

    return _check_jobs(suite, answer, data, invoke)


def _check_jobs(
    suite: Doc,
    answer: str,
    data: Doc,
    invoke: Callable[[Doc, Doc, list[Any]], tuple[str, list[Any]]],
    *,
    payload_limit: int | None = None,
) -> list[Doc]:
    """Run logical jobs after the launcher authenticates its environment and asset."""
    jobs, submitted, _ = _prepare(suite, answer)
    inputs = [t["input"] for t in data["tests"]]
    # Keep references to the at most four trees and vectors, never a batch of
    # encoded payloads. A later oversized edit or probe must block every job.
    prepared = []
    for job in jobs:
        role = job["role"]
        files, probes = data["files"], inputs
        if role != "before":
            assert submitted is not None
            if role == "after":
                files = {**files, **submitted["edits"]}
            else:
                probes = [submitted["probe"]]
                if role != "probe":
                    files = data["references"][int(role == "alternate")]
        require(
            digest(tree(files)) == job["tree"] and digest(probes) == job["inputs"],
            "project invocation differs",
        )
        if payload_limit is not None:
            require(
                len(encode({"files": files, "inputs": probes})) <= payload_limit,
                "external project input too large",
            )
        prepared.append((job, files, probes))
    runs = []
    for job, files, probes in prepared:
        status, outputs = invoke(job, files, probes)
        require(
            status != "observed"
            or (isinstance(outputs, list) and len(outputs) == job["count"]),
            "project output count differs",
        )
        runs.append(
            {
                **job,
                "status": status,
                "outputs": digest(outputs) if status == "observed" else None,
            }
        )
    replay(suite, answer, runs)
    # Only the asset holder can match a probe inside a protected vector.
    if len(runs) == 4 and suite["count"] > 1 and references_agree(runs):
        assert submitted is not None
        probe = submitted["probe"]
        for test in data["tests"]:
            # Only reject unequal JSON here. Equal values (e.g. True and 1)
            # and every repeat still need the exact canonical comparison.
            value = test["input"]
            try:
                if value != probe:
                    continue
            except RecursionError:
                # Deep comparisons may run out of stack before serialization.
                pass
            if digest([value]) == runs[3]["inputs"]:
                require(
                    runs[1]["outputs"] == digest([test["expected"]]),
                    "probe contradicts expected project result",
                )
    return runs


def replay(suite: Doc, answer: str, runs: list[Doc]) -> tuple[int | None, str]:
    jobs, candidate, failure = _prepare(suite, answer)
    require(
        isinstance(runs, list) and len(jobs) == len(runs), "incomplete project runs"
    )
    for job, run in zip(jobs, runs, strict=True):
        fields(run, "role tree driver environment count inputs status outputs")
        outputs = run["outputs"]
        require(
            encode(job) == encode({k: run[k] for k in job})
            and (
                (
                    run["status"] == "observed"
                    and isinstance(outputs, str)
                    and re.fullmatch("sha256:[a-f0-9]{64}", outputs)
                )
                or (
                    run["status"] in ("interrupted", "invalid", "infrastructure")
                    and outputs is None
                )
            ),
            "unbound project observation",
        )
    # A vector digest identifies a single probe only for the same singleton.
    if len(runs) == 4 and suite["count"] == 1 and suite["inputs"] == runs[3]["inputs"]:
        check_probe_consistency(runs, suite["expected"])
    if runs[0]["status"] != "observed":
        return None, "infrastructure"
    expected = suite["expected"]
    require(
        (runs[0]["outputs"] != expected) == suite["faulty"],
        "project starting behavior contradicts plan",
    )
    if any(r["status"] in ("interrupted", "infrastructure") for r in runs[1:]):
        return None, "infrastructure"
    if failure:
        return 0, failure
    if len(runs) == 2:
        if runs[1]["status"] == "invalid":
            return 0, "invalid_submission"
        if runs[1]["outputs"] != expected:
            return 0, "functional_failure"
    if len(runs) == 4:
        assert candidate is not None
        a, b, found = (r["outputs"] for r in runs[1:])
        if a is None or found is None or a != b:
            return None, "unresolved_probe"
        proposed = expected_commitment([candidate["expected"]])
        if proposed is None:
            return 0, "invalid_submission"
        if a != proposed or a == found:
            return 0, "missed_defect"
    return 1, "review_required"

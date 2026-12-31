"""Bind an operator's isolated project harness to the existing protected jobs."""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import projects, protected
from .contracts import Doc, digest, encode, fields, read, require


def _observation(job: Doc, result: Doc) -> tuple[str, list[Any]]:
    fields(result, "request status outputs")
    require(result["request"] == digest(job), "external project request differs")
    status, values = result["status"], result["outputs"]
    if status != "observed":
        require(
            status in ("interrupted", "invalid", "infrastructure") and values is None,
            "invalid external project status or outputs",
        )
        return status, []
    require(isinstance(values, list), "external project requires ordered outputs")
    # Python encoders can silently coerce tuples and non-string object keys.
    # Commit only to an unambiguous JSON vector, isolated from the adapter.
    raw = encode(values)
    require(len(raw) <= projects.ASSET_LIMIT, "external project outputs too large")
    outputs: list[Any] = json.loads(raw)
    require(outputs == values, "invalid external project values")
    return status, outputs


def run_external_project_checks(
    suite: Doc,
    answer: str,
    asset_path: Path,
    *,
    environment: Doc,
    driver: str,
    execute: Callable[[Doc, bytes], Doc],
) -> list[Doc]:
    """Run a separately approved harness and return ordinary protected run records.

    The operator supplies the asset, detached driver text, environment and Python
    callback independently of the plan. The version 1 environment contains the
    language and SHA-256 commitments to the image, dependencies, runner and
    driver. The suite pins its canonical digest. The runner commitment covers
    the fixed invocation, resource limits and file layout.

    The callback must check the actual image and dependency inventory, protect
    the driver and dependencies from edits, enforce isolation and bound output
    before reading it. It receives a project request and canonical JSON bytes
    containing environment, driver, files and ordered inputs. Return the digest
    of the request as "request", a "status" of "observed" and the complete
    ordered "outputs" array. For "interrupted", "invalid" or "infrastructure"
    return null outputs. Expected answers and signing keys stay with the
    operator. No plan or evidence selects a callback.
    """
    protected._validate_request(suite, answer)
    require(callable(execute), "missing project harness")
    protected.validate(suite)
    fields(environment, "version language image dependencies runner driver")
    require(
        type(environment["version"]) is int
        and environment["version"] == 1
        and environment["language"] == suite["language"]
        and all(
            isinstance(environment[k], str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", environment[k])
            for k in ("image", "dependencies", "runner")
        )
        and isinstance(driver, str)
        and driver.strip()
        and "\x00" not in driver
        and digest(driver) == environment["driver"] == suite["driver"]
        and digest(environment) == suite["environment"],
        "external project environment or driver differs",
    )
    suite = deepcopy(suite)
    metadata = {"environment": environment.copy(), "driver": driver}
    data = read(asset_path, projects.ASSET_LIMIT)
    projects.checked_asset(suite, data)

    # The file and input checks reserve space for a bounded edit or probe.
    # Measure those payloads again only if the external metadata leaves less
    # room than the built-in worker. Include JSON escaping in the exact size.
    empty: Doc = {"files": {}, "inputs": []}
    overhead = len(encode(metadata | empty)) - len(encode(empty))
    remaining = projects.ASSET_LIMIT - overhead

    def invoke(job: Doc, files: Doc, probes: list[Any]) -> tuple[str, list[Any]]:
        payload = encode({**metadata, "files": files, "inputs": probes})
        require(
            len(payload) <= projects.ASSET_LIMIT, "external project input too large"
        )
        return _observation(job, execute(job.copy(), payload))

    return protected._check_jobs(
        suite,
        answer,
        data,
        invoke,
        payload_limit=remaining if remaining < projects._PROGRAM_LIMIT else None,
    )

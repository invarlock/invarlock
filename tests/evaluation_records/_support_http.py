"""Loopback HTTP service and synthetic worker observations."""

from __future__ import annotations

import copy
import hashlib
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

from tests.evaluation_records import _support_recipient as FIXTURE

HERE = Path(__file__).resolve().parents[2] / "examples/integrations/evaluator-live"
COMMON = FIXTURE.COMMON
HTTP = COMMON.module("http_service")
CAPTURE = COMMON.module("capture")
CAPABILITY = hashlib.sha256(b"private test-only HTTP capability").hexdigest()


def capability_file(path):
    path.write_text(CAPABILITY, encoding="ascii")
    path.chmod(0o600)
    return path


def unused_port():
    with socket.socket() as channel:
        channel.bind(("127.0.0.1", 0))
        return channel.getsockname()[1]


def setup(tmp_path, evaluator="inspect-ai"):
    original = tmp_path / "original"
    original.mkdir()
    protocol, _ = FIXTURE.fixture(original, "inspect-ai")
    protocol["evaluators"] = [evaluator]
    protocol["versions"] = {evaluator: COMMON.versions()[evaluator]}
    protocol["limits"] = {"max_requests": 2, "max_seconds": 30}
    protocol["http_services"] = {}
    for role in ("baseline", "subject"):
        protocol["models"][role].update(
            id=f"synthetic-{role}", revision=role + "-revision"
        )
        protocol["http_services"][role] = {
            "provider": "local-test",
            "service": "synthetic-http",
            "deployment": role,
            "endpoint": f"http://127.0.0.1:{unused_port()}/v1/tasks",
            "requested_model": "same-requested-alias",
            "helper_sha256": HTTP.sha((HERE / "http_service.py").read_bytes()),
        }
    return protocol, original


def observation(protocol, original, role, request):
    case = next(c for c in protocol["cases"] if c["id"] == request["case_id"])
    candidates = [
        COMMON.read(p) for p in (original / role / "tasks").glob("*.response.json")
    ]
    result = copy.deepcopy(
        next(v["result"] for v in candidates if v["request"]["case_id"] == case["id"])
    )
    execution = result["metadata"]["invarlock_model_execution"]
    execution.update(
        request=request,
        protocol_digest=request["protocol_digest"],
        model=protocol["models"][role],
    )
    return {"request": request, "result": result}


def native(evaluator, cases, task, workdir):
    rows = []
    for case in cases:
        result = task(case)
        metadata = {**case["metadata"], **result["metadata"]}
        if evaluator == "inspect-ai":
            row = {
                "id": case["id"],
                "input": case["input"],
                "target": case["expected"],
                "metadata": metadata,
                "output": {"choices": [{"message": {"content": result["output"]}}]},
            }
        elif evaluator == "langfuse":
            row = {
                "item": {
                    "id": case["id"],
                    "input": case["input"],
                    "expected_output": case["expected"],
                    "metadata": metadata,
                },
                "output": result["output"],
                "evaluations": [],
                "trace_id": "synthetic",
                "dataset_run_id": None,
            }
        elif evaluator == "lm-evaluation-harness":
            row = {
                "doc_id": case["id"],
                "doc": case,
                "target": case["expected"],
                "arguments": [[case["input"], {}]],
                "filtered_resps": [result["output"]],
                "metadata": metadata,
            }
        else:
            row = {
                "testIdx": len(rows),
                "promptIdx": 0,
                "prompt": {"raw": case["input"]},
                "testCase": {
                    "vars": {"prompt": case["input"], "case_id": case["id"]},
                    "metadata": {
                        **metadata,
                        "invarlock_id": case["id"],
                        "invarlock_expected": case["expected"],
                    },
                },
                "response": {"output": result["output"]},
                "success": True,
                "score": 1,
            }
        rows.append(row)
    if evaluator == "inspect-ai":
        return {"version": 2, "status": "success", "samples": rows}
    if evaluator == "langfuse":
        return {
            "name": "synthetic",
            "run_name": "synthetic-run",
            "experiment_id": "synthetic",
            "run_evaluations": [],
            "item_results": rows,
        }
    return rows


def captured(tmp_path, monkeypatch, evaluator="inspect-ai"):
    protocol, original = setup(tmp_path, evaluator)
    monkeypatch.setattr(CAPTURE, "local_environment", lambda *a, **k: None)
    monkeypatch.setattr(
        CAPTURE.importlib.metadata, "version", lambda _: protocol["versions"][evaluator]
    )
    package = tmp_path / "promptfoo"
    package.mkdir()
    COMMON.write(package / "package.json", {"version": protocol["versions"][evaluator]})
    monkeypatch.setenv("INVARLOCK_PROMPTFOO_PACKAGE", str(package))
    load = COMMON.module
    monkeypatch.setattr(
        COMMON,
        "module",
        lambda name: SimpleNamespace(run=native) if name == "harness" else load(name),
    )
    manifests = {}
    for role in ("baseline", "subject"):
        monkeypatch.setattr(
            COMMON.TaskClient,
            "exchange",
            lambda self, request, role=role: COMMON.encoded(
                observation(protocol, original, role, request)
            ),
        )
        server, clients = HTTP.make_server(
            protocol,
            role,
            "unused",
            tmp_path / (role + "-server"),
            capability=CAPABILITY,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Earlier in-process CLI checks install the core's default deny policy.
            # Real captures use SDK-only processes; permit this test's loopback phase.
            from invarlock.security import temporarily_allow_network

            with temporarily_allow_network():
                manifests[role] = CAPTURE.capture(
                    protocol,
                    role,
                    evaluator,
                    None,
                    tmp_path / role,
                    http_capability_file=capability_file(
                        tmp_path / (role + "-capability")
                    ),
                )
            assert len(clients[evaluator].complete()) == 2
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    protocol_path = tmp_path / "protocol.json"
    COMMON.write(protocol_path, protocol)
    return (
        protocol,
        manifests,
        [
            protocol_path,
            COMMON.digest(protocol),
            tmp_path / "baseline",
            tmp_path / "subject",
            evaluator,
        ],
    )

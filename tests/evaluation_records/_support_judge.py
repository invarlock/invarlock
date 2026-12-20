"""Judge admission inputs for synthetic captures."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tests.evaluation_records._support_recipient import fixture

HERE = Path(__file__).resolve().parents[2] / "examples/integrations/evaluator-live"
SPEC = importlib.util.spec_from_file_location("live_judge_example", HERE / "judge.py")
LIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIVE)
COMMON = LIVE.common


def inputs(tmp_path, *, gpu=False):
    """Synthetic file-contract fixture; the cuda label does not execute a GPU."""
    protocol, args = fixture(tmp_path, metadata={"source_cluster_id": "synthetic-unit"})
    if gpu:
        protocol["configuration"]["device"] = "cuda"
        protocol["acceptance"]["normalized_nll"]["metrics"][0]["configuration"][
            "configuration_digest"
        ] = COMMON.digest(protocol["configuration"])
        args[0].write_bytes(COMMON.encoded(protocol))
        args[1] = COMMON.digest(protocol)
        for role in ("baseline", "subject"):
            directory = tmp_path / role
            role_protocol = {**protocol, "role": role}
            (directory / "protocol.json").write_bytes(COMMON.encoded(role_protocol))
            native = COMMON.read(directory / "native.json")
            for path in list((directory / "tasks").glob("*.response.json")):
                response = COMMON.read(path)
                request = {
                    **response["request"],
                    "protocol_digest": COMMON.digest(role_protocol),
                }
                result = response["result"]
                execution = result["metadata"]["invarlock_model_execution"]
                execution.update(
                    request=request,
                    protocol_digest=request["protocol_digest"],
                    configuration=protocol["configuration"],
                )
                result["metadata"]["invarlock_likelihood"]["configuration_digest"] = (
                    COMMON.digest(protocol["configuration"])
                )
                path.unlink()
                path.with_name(path.name.replace(".response.", ".request.")).unlink()
                stem = COMMON.digest(request).removeprefix("sha256:")
                COMMON.write(directory / "tasks" / (stem + ".request.json"), request)
                COMMON.write(
                    directory / "tasks" / (stem + ".response.json"),
                    {"request": request, "result": result},
                )
                case = next(
                    case
                    for case in protocol["cases"]
                    if case["id"] == request["case_id"]
                )
                sample = next(
                    sample for sample in native["samples"] if sample["id"] == case["id"]
                )
                sample["metadata"] = {
                    **case["metadata"],
                    **LIVE.RECIPIENT.bindings.bind_result(
                        result, case, "inspect-ai", "0.3.254"
                    )["metadata"],
                }
            (directory / "native.json").write_bytes(COMMON.encoded(native))
            manifest = COMMON.read(directory / "capture.json")
            manifest.update(
                protocol_digest=COMMON.digest(role_protocol),
                native_sha256=LIVE.sha((directory / "native.json").read_bytes()),
            )
            (directory / "capture.json").write_bytes(COMMON.encoded(manifest))
    index = tmp_path / "capture-index.json"
    COMMON.write(
        index, {"inspect-ai": {"baseline": str(args[2]), "subject": str(args[3])}}
    )
    return args[0], args[1], index

"""Validate runner requests and enforce agreement with static inspection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from invarlock.runtime_providers import _tensorrt_llm_inspection as inspection
from invarlock.runtime_providers import tensorrt_llm_runner as runner
from invarlock.runtime_providers._tensorrt_llm_execution import (
    TensorRTLLMExecutionError,
)
from tests.runtime._support_tensorrt_requests import (
    _runtime_batch_request,
    _runtime_request,
)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda request: request.update({"extra": True}), "fields are not closed"),
        (
            lambda request: request["records"][0].update({"extra": True}),
            "record fields are not closed",
        ),
        (
            lambda request: request["records"].append(dict(request["records"][0])),
            "record IDs must be unique",
        ),
        (lambda request: request.update({"records": []}), "records count"),
    ],
)
def test_runner_batch_request_schema_is_closed(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:  # noqa: ANN001
    payload, _engine = _runtime_batch_request(tmp_path)
    request = json.loads(payload)
    mutation(request)

    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_batch_request(  # noqa: SLF001
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        )


def test_runner_batch_rejects_more_records_than_configured_batch_size(
    tmp_path: Path,
) -> None:
    payload, _engine = _runtime_batch_request(
        tmp_path,
        records=[
            {"input_text": f"prompt {index}", "record_id": f"record/{index}"}
            for index in range(5)
        ],
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="configured batch_size"):
        runner._parse_batch_request(payload)  # noqa: SLF001


def test_runner_rejects_noncanonical_json_request(tmp_path: Path) -> None:
    payload, _engine = _runtime_request(tmp_path)
    noncanonical = json.dumps(json.loads(payload), indent=2).encode()

    with pytest.raises(runner.TensorRTLLMRunnerError, match="not canonical JSON"):
        runner._parse_request(noncanonical)  # noqa: SLF001


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda request: request["settings"].update({"allow_network": True}),
            "network access",
        ),
        (
            lambda request: request["settings"].update({"extra": 1}),
            "not closed",
        ),
        (
            lambda request: request["settings"].update({"context_length": 65}),
            "context_length exceeds",
        ),
        (
            lambda request: request["settings"].update({"batch_size": 9}),
            "batch_size exceeds",
        ),
        (
            lambda request: request["settings"].update(
                {"context_length": 64, "max_output_tokens": 33}
            ),
            "sequence limit",
        ),
    ],
)
def test_runner_rejects_invalid_closed_requests(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:  # noqa: ANN001
    payload, _engine = _runtime_request(tmp_path)
    request = json.loads(payload)
    mutation(request)

    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_request(  # noqa: SLF001
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        )


@pytest.mark.parametrize("field", ["world_size", "tp_size", "pp_size", "cp_size"])
@pytest.mark.parametrize("value", [True, False, 2])
def test_runner_and_inspector_reject_invalid_rank_counts(
    tmp_path: Path, field: str, value: object
) -> None:
    payload, engine = _runtime_request(tmp_path)
    path = engine / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["pretrained_config"]["mapping"][field] = value
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(TensorRTLLMExecutionError, match="single-rank engines"):
        inspection._validate_engine_contract(config)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="single-rank engines"):
        runner._parse_request(payload)


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("max_batch_size", 1024),
        ("max_input_len", 1024 * 1024),
        ("max_seq_len", 2 * 1024 * 1024),
    ],
)
def test_runner_and_inspector_agree_on_engine_limits(
    tmp_path: Path, field: str, maximum: int
) -> None:
    payload, engine = _runtime_request(tmp_path)
    path = engine / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    del config["pretrained_config"]["mapping"]["cp_size"]
    config["build_config"][field] = maximum
    path.write_text(json.dumps(config), encoding="utf-8")

    request = runner._parse_request(payload)
    assert runner._engine_limits(
        request.engine_config
    ) == inspection._validate_engine_contract(config)

    for invalid in (True, 0, maximum + 1):
        config["build_config"][field] = invalid
        message = f"engine {field} is outside the supported bound"
        with pytest.raises(TensorRTLLMExecutionError, match=message):
            inspection._validate_engine_contract(config)
        with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
            runner._engine_limits(config)


def test_runner_rejects_multi_rank_engine(tmp_path: Path) -> None:
    payload, engine = _runtime_request(tmp_path)
    engine.joinpath("rank1.engine").write_bytes(b"second-rank")

    with pytest.raises(runner.TensorRTLLMRunnerError, match="single-rank"):
        runner._parse_request(payload)  # noqa: SLF001


def test_runner_rejects_nonregular_engine_payload_and_open_layout(
    tmp_path: Path,
) -> None:
    payload, engine = _runtime_request(tmp_path)
    engine.joinpath("rank0.engine").unlink()
    engine.joinpath("rank0.engine").mkdir()
    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-regular or empty"):
        runner._parse_request(payload)  # noqa: SLF001

    engine.joinpath("rank0.engine").rmdir()
    engine.joinpath("rank0.engine").write_bytes(b"authenticated-engine")
    request = json.loads(payload)
    tokenizer = engine.parent / "renamed-tokenizer.json"
    Path(request["tokenizer_contract"]).rename(tokenizer)
    request["tokenizer_contract"] = str(tokenizer)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="closed layout"):
        runner._parse_request(  # noqa: SLF001
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("extra", True, "fields are not closed"),
        ("format_version", "unsupported", "version is unsupported"),
        ("tokenizer_json", {}, "non-empty object"),
        ("add_special_tokens", True, "add_special_tokens=false"),
        ("skip_special_tokens", False, "skip_special_tokens=true"),
        (
            "clean_up_tokenization_spaces",
            True,
            "clean_up_tokenization_spaces=false",
        ),
    ],
)
def test_runner_rejects_noncanonical_tokenizer_contract_controls(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    payload, engine = _runtime_request(tmp_path)
    tokenizer_path = engine.parent / "tokenizer.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer[field] = value
    tokenizer_path.write_text(
        json.dumps(tokenizer, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_request(payload)  # noqa: SLF001


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda config: config.update({"extra": True}), "fields are not closed"),
        (
            lambda config: config.update({"pretrained_config": []}),
            "sections must be objects",
        ),
        (
            lambda config: config["pretrained_config"].update({"mapping": []}),
            "mapping must be an object",
        ),
        (
            lambda config: config["pretrained_config"]["mapping"].update(
                {"world_size": 2}
            ),
            "single-rank engines",
        ),
        (
            lambda config: config["pretrained_config"]["mapping"].update(
                {"cp_size": 2}
            ),
            "single-rank engines",
        ),
    ],
)
def test_runner_rejects_open_or_multirank_engine_configuration(
    tmp_path: Path,
    mutation,
    message: str,
) -> None:  # noqa: ANN001
    payload, engine = _runtime_request(tmp_path)
    config_path = engine / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    mutation(config)
    config_path.write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_request(payload)  # noqa: SLF001

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.runtime_providers import tensorrt_llm_runner as runner


@pytest.mark.parametrize("failure", ["second_dup", "sink_open", "restore_stdout"])
def test_backend_output_cleanup_survives_acquisition_and_restore_errors(
    monkeypatch, failure
):
    real_dup, real_open, real_stat = os.dup, os.open, os.fstat
    acquired = []
    restored = []

    def duplicate(descriptor):
        if failure == "second_dup" and acquired:
            raise OSError("second_dup")
        result = real_dup(descriptor)
        acquired.append(result)
        return result

    def open_sink(*args, **kwargs):
        if failure == "sink_open":
            raise OSError("sink_open")
        result = real_open(*args, **kwargs)
        acquired.append(result)
        return result

    def redirect(source, destination):
        if source == acquired[-1]:
            return
        restored.append(destination)
        if failure == "restore_stdout" and destination == 1:
            raise OSError("restore_stdout")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "dup", duplicate)
            patch.setattr(os, "open", open_sink)
            patch.setattr(os, "dup2", redirect)
            with pytest.raises(OSError, match=failure):
                with runner._silence_backend_output():
                    pass
        for descriptor in acquired:
            with pytest.raises(OSError):
                real_stat(descriptor)
        if failure == "restore_stdout":
            assert set(restored) == {1, 2}
    finally:
        for descriptor in acquired:
            try:
                os.close(descriptor)
            except OSError:
                pass


def test_canonical_request_and_text_identifiers_reject_unsafe_unicode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="canonical JSON"):
        runner._canonical_request(b'{"value":"\\ud800"}')  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="input_text must be text"):
        runner._input_text(1)  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="valid UTF-8"):
        runner._input_text("\ud800")  # noqa: SLF001
    monkeypatch.setattr(runner, "_MAX_TEXT_BYTES", 1)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="byte limit"):
        runner._input_text("ab")  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-empty text"):
        runner._record_id("")  # noqa: SLF001
    with pytest.raises(runner.TensorRTLLMRunnerError, match="valid UTF-8"):
        runner._record_id("\ud800")  # noqa: SLF001
    monkeypatch.setattr(runner, "_MAX_RECORD_ID_BYTES", 1)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="byte limit"):
        runner._record_id("ab")  # noqa: SLF001


@pytest.mark.parametrize(
    ("payload_object", "message"),
    [
        ({}, "fields are not closed"),
        (
            {
                "engine_bundle": "/engine",
                "format_version": "wrong",
                "input_text": "prompt",
                "protocol_version": "invarlock/tensorrt-llm-runner-protocol-v1",
                "settings": {},
                "tokenizer_contract": "/tokenizer.json",
            },
            "format is unsupported",
        ),
        (
            {
                "engine_bundle": "/engine",
                "format_version": "invarlock/tensorrt-llm-runner-request-v1",
                "input_text": "prompt",
                "protocol_version": "wrong",
                "settings": {},
                "tokenizer_contract": "/tokenizer.json",
            },
            "protocol version is unsupported",
        ),
    ],
)
def test_single_request_rejects_protocol_drift(
    payload_object: dict[str, object], message: str
) -> None:
    payload = json.dumps(payload_object, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_request(payload)  # noqa: SLF001


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("format_version", "wrong", "format is unsupported"),
        ("protocol_version", "wrong", "protocol version is unsupported"),
    ],
)
def test_batch_request_rejects_protocol_drift(
    field: str,
    value: str,
    message: str,
) -> None:
    request = {
        "engine_bundle": "/engine",
        "format_version": "invarlock/tensorrt-llm-runner-batch-request-v1",
        "protocol_version": "invarlock/tensorrt-llm-runner-protocol-v1",
        "records": [{"input_text": "prompt", "record_id": "one"}],
        "settings": {},
        "tokenizer_contract": "/tokenizer.json",
    }
    request[field] = value
    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._parse_batch_request(  # noqa: SLF001
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        )


@pytest.mark.parametrize(
    ("ipv4", "ipv6", "message"),
    [
        ("", "", "IPv4 route table"),
        ("Iface Destination\neth0 short\n", "", "IPv4 route table"),
        ("Iface\neth0 0 0 0 0 0 0 0 0 0 0\n", "short", "IPv6 route table"),
        (
            "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT\n",
            "short ipv6\n",
            "IPv6 route table",
        ),
        (
            "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT\n"
            "eth0 0 0 0 0 0 0 0 0 0 0\n",
            "",
            "network-disabled",
        ),
    ],
)
def test_runner_rejects_unverifiable_or_routable_network_tables(
    tmp_path: Path,
    ipv4: str,
    ipv6: str,
    message: str,
) -> None:
    ipv4_path = tmp_path / "route"
    ipv6_path = tmp_path / "ipv6_route"
    ipv4_path.write_text(ipv4, encoding="ascii")
    ipv6_path.write_text(ipv6, encoding="ascii")
    with pytest.raises(runner.TensorRTLLMRunnerError, match=message):
        runner._require_isolated_network_namespace(  # noqa: SLF001
            ipv4_route_path=ipv4_path,
            ipv6_route_path=ipv6_path,
        )


def test_runner_reads_both_tables_before_validating_routes(tmp_path: Path) -> None:
    ipv4 = tmp_path / "route"
    ipv4.write_text("invalid header", encoding="ascii")
    with pytest.raises(
        runner.TensorRTLLMRunnerError,
        match="runner cannot verify the network namespace",
    ) as failure:
        runner._require_isolated_network_namespace(
            ipv4_route_path=ipv4, ipv6_route_path=tmp_path / "missing"
        )
    assert isinstance(failure.value.__cause__, FileNotFoundError)


def test_runtime_boundary_and_backend_version_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import invarlock.runtime_security_helpers as security

    monkeypatch.setattr(security, "strict_container_boundary_present", lambda: False)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="container boundary"):
        runner._require_runtime_boundary()  # noqa: SLF001

    calls: list[bool] = []
    monkeypatch.setattr(security, "strict_container_boundary_present", lambda: True)
    monkeypatch.setattr(
        runner,
        "_require_isolated_network_namespace",
        lambda: calls.append(True),
    )
    runner._require_runtime_boundary()  # noqa: SLF001
    assert calls == [True]

    monkeypatch.setattr(
        runner.importlib.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(
            importlib.metadata.PackageNotFoundError("missing")
        ),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="not installed"):
        runner._require_backend_version()  # noqa: SLF001

    monkeypatch.setattr(runner.importlib.metadata, "version", lambda _name: "wrong")
    with pytest.raises(runner.TensorRTLLMRunnerError, match="not pinned"):
        runner._require_backend_version()  # noqa: SLF001

    monkeypatch.setattr(
        runner.importlib.metadata,
        "version",
        lambda _name: runner._BACKEND_VERSION,  # noqa: SLF001
    )
    runner._require_backend_version()  # noqa: SLF001


def test_backend_file_identity_rejects_missing_empty_and_unsafe_inventory(
    tmp_path: Path,
) -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="unavailable"):
        runner._hash_regular_backend_file(  # noqa: SLF001
            tmp_path / "missing",
            logical_name="backend.py",
        )
    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(runner.TensorRTLLMRunnerError, match="non-empty regular"):
        runner._hash_regular_backend_file(directory, logical_name="backend.py")  # noqa: SLF001
    candidate = tmp_path / "backend.py"
    candidate.write_text("code", encoding="utf-8")
    with pytest.raises(runner.TensorRTLLMRunnerError, match="inventory is invalid"):
        runner._hash_regular_backend_file(candidate, logical_name="../backend.py")  # noqa: SLF001


def test_backend_file_identity_detects_mutation_during_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = tmp_path / "backend.py"
    candidate.write_text("code", encoding="utf-8")
    opened = candidate.stat()
    monkeypatch.setattr(
        runner.os,
        "fstat",
        lambda _descriptor: SimpleNamespace(
            st_dev=opened.st_dev,
            st_ino=opened.st_ino,
            st_size=opened.st_size + 1,
            st_mtime_ns=opened.st_mtime_ns,
            st_ctime_ns=opened.st_ctime_ns,
        ),
    )

    with pytest.raises(runner.TensorRTLLMRunnerError, match="changed while"):
        runner._hash_regular_backend_file(  # noqa: SLF001
            candidate,
            logical_name="backend.py",
        )


def test_backend_inventory_rejects_missing_unavailable_and_oversized_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_require_backend_version", lambda: None)
    monkeypatch.setattr(
        runner.importlib.metadata,
        "distribution",
        lambda _name: (_ for _ in ()).throw(
            importlib.metadata.PackageNotFoundError("missing")
        ),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="not installed"):
        runner._observed_backend_build_sha256()  # noqa: SLF001

    monkeypatch.setattr(
        runner.importlib.metadata,
        "distribution",
        lambda _name: SimpleNamespace(files=None),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="inventory is unavailable"):
        runner._observed_backend_build_sha256()  # noqa: SLF001

    monkeypatch.setattr(
        runner.importlib.metadata,
        "distribution",
        lambda _name: SimpleNamespace(files=[]),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="inventory is incomplete"):
        runner._observed_backend_build_sha256()  # noqa: SLF001

    files = [*runner._CRITICAL_BACKEND_FILES]  # noqa: SLF001
    files.extend(f"tensorrt_llm/native_{index}.so" for index in range(257))
    monkeypatch.setattr(
        runner.importlib.metadata,
        "distribution",
        lambda _name: SimpleNamespace(files=files),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="exceeds the file bound"):
        runner._observed_backend_build_sha256()  # noqa: SLF001


def test_driver_and_cuda_runtime_version_failures_are_actionable(
    tmp_path: Path,
) -> None:
    with pytest.raises(runner.TensorRTLLMRunnerError, match="unavailable"):
        runner._read_driver_version(version_path=tmp_path / "missing")  # noqa: SLF001
    version = tmp_path / "version"
    version.write_text("not a driver version", encoding="ascii")
    with pytest.raises(runner.TensorRTLLMRunnerError, match="not canonical"):
        runner._read_driver_version(version_path=version)  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="cannot be observed"):
        runner._read_cuda_runtime_version(  # noqa: SLF001
            library_loader=lambda _name: (_ for _ in ()).throw(OSError("missing"))
        )


def test_cuda_device_observation_rejects_absent_and_invalid_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    )
    monkeypatch.setattr(runner.importlib, "import_module", lambda _name: unavailable)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="device is unavailable"):
        runner._observe_cuda_device()  # noqa: SLF001

    invalid = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: -1,
            get_device_name=lambda _index: "GPU",
            get_device_capability=lambda _index: (9, 0),
        )
    )
    monkeypatch.setattr(runner.importlib, "import_module", lambda _name: invalid)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="identity is invalid"):
        runner._observe_cuda_device()  # noqa: SLF001

    invalid.cuda.current_device = lambda: 0
    invalid.cuda.get_device_capability = lambda _index: (True, 0)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="capability is invalid"):
        runner._observe_cuda_device()  # noqa: SLF001


def test_cuda_device_observation_binds_live_version_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: 0,
            get_device_name=lambda _index: "NVIDIA H200",
            get_device_capability=lambda _index: (9, 0),
        )
    )
    monkeypatch.setattr(runner.importlib, "import_module", lambda _name: observed)
    monkeypatch.setattr(runner, "_read_driver_version", lambda: "570.00")
    monkeypatch.setattr(runner, "_read_cuda_runtime_version", lambda: "12.8")

    device = runner._observe_cuda_device()  # noqa: SLF001

    assert device == runner._ObservedDevice(  # noqa: SLF001
        device_name="NVIDIA H200",
        compute_capability="9.0",
        driver_version="570.00",
        cuda_runtime_version="12.8",
    )


def test_backend_and_tokenizer_adapters_reject_ambiguous_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = {
        "tensorrt_llm": SimpleNamespace(SamplingParams=lambda **_kwargs: None),
        "tensorrt_llm._tensorrt_engine": SimpleNamespace(LLM=object()),
        "transformers": SimpleNamespace(PreTrainedTokenizerFast=lambda **_kwargs: None),
        "tokenizers": SimpleNamespace(
            Tokenizer=SimpleNamespace(from_str=lambda _value: None)
        ),
    }
    monkeypatch.setattr(runner, "_require_backend_version", lambda: None)
    monkeypatch.setattr(runner.importlib, "import_module", modules.__getitem__)
    with pytest.raises(runner.TensorRTLLMRunnerError, match="connector API"):
        runner._load_backend()  # noqa: SLF001

    contract = runner._TokenizerContract(  # noqa: SLF001
        tokenizer_json={"version": "1", "model": {"type": "test"}},
        eos_token_id=1,
        pad_token_id=0,
        add_special_tokens=False,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    backend = runner._Backend(  # noqa: SLF001
        llm=lambda **_kwargs: None,
        sampling_params=lambda **_kwargs: None,
        fast_tokenizer=lambda **_kwargs: None,
        raw_tokenizer_from_str=lambda _value: SimpleNamespace(
            id_to_token=lambda _token_id: None
        ),
    )
    with pytest.raises(runner.TensorRTLLMRunnerError, match="IDs are unavailable"):
        runner._tokenizer_from_contract(contract, backend)  # noqa: SLF001

    with pytest.raises(runner.TensorRTLLMRunnerError, match="invalid IDs"):
        runner._prompt_token_ids(  # noqa: SLF001
            SimpleNamespace(encode=lambda *_args, **_kwargs: [True]),
            "prompt",
            add_special_tokens=False,
        )

    with pytest.raises(runner.TensorRTLLMRunnerError, match="completion count"):
        runner._validated_generation_output(  # noqa: SLF001
            SimpleNamespace(finished=True, outputs=[])
        )

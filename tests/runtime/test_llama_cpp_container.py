"""Validate llama.cpp CPU identity, image bindings and network isolation."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.runtime_providers import llama_cpp
from invarlock.runtime_providers.llama_cpp import LlamaCppProvider
from invarlock.runtime_providers.llama_cpp_session import LlamaCppExecutionError
from tests.runtime._support_llama_cpp import (
    _IMAGE_DIGEST,
    _configure_llama_cpp_boundary,
    _runtime_inputs,
)

_REQUIRE_ISOLATED_NETWORK_NAMESPACE = llama_cpp._require_isolated_network_namespace
_OBSERVE_LINUX_CPU = llama_cpp._observe_linux_cpu


@pytest.fixture(autouse=True)
def _authenticated_test_container(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_llama_cpp_boundary(monkeypatch)


def _set_linux_cpuinfo(
    monkeypatch: pytest.MonkeyPatch, cpuinfo: Path, *, machine: str | None = None
) -> None:
    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama_cpp, "_CPU_INFO_PATH", cpuinfo)
    if machine is not None:
        monkeypatch.setattr(
            llama_cpp.os, "uname", lambda: type("U", (), {"machine": machine})()
        )


def test_llama_cpp_observes_linux_cpu_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    payload = b"processor: 0\nmodel name: Test CPU 9000\nfeatures: test\n"
    cpuinfo.write_bytes(payload)
    _set_linux_cpuinfo(monkeypatch, cpuinfo, machine="x86_64")

    facts = _OBSERVE_LINUX_CPU()

    assert facts.device_kind == "cpu"
    canonical_identity = b'{"fields":{"features":["test"],"model name":["Test CPU 9000"]},"machine":"x86_64"}'
    assert facts.device_name == (
        "Test CPU 9000 [x86_64; cpu_identity_sha256="
        + hashlib.sha256(canonical_identity).hexdigest()
        + "]"
    )


def test_llama_cpp_cpu_identity_ignores_transient_frequency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    _set_linux_cpuinfo(monkeypatch, cpuinfo, machine="x86_64")

    cpuinfo.write_text(
        "processor: 0\nmodel name: Stable CPU\ncpu MHz: 800.125\nflags: a b\n",
        encoding="utf-8",
    )
    first = _OBSERVE_LINUX_CPU()
    cpuinfo.write_text(
        "processor: 0\nmodel name: Stable CPU\ncpu MHz: 4200.875\nflags: a b\n",
        encoding="utf-8",
    )
    second = _OBSERVE_LINUX_CPU()

    assert first == second


def test_llama_cpp_rejects_unobservable_cpu_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cpuinfo-target"
    target.write_text("model name: Test CPU\n", encoding="utf-8")
    link = tmp_path / "cpuinfo"
    link.symlink_to(target)
    _set_linux_cpuinfo(monkeypatch, link)

    with pytest.raises(ValueError, match="cannot observe"):
        _OBSERVE_LINUX_CPU()


def test_llama_cpp_cpu_identity_requires_a_bounded_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_linux_cpuinfo(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="not a regular file"):
        _OBSERVE_LINUX_CPU()

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_bytes(b"model name: Test CPU\n")
    _set_linux_cpuinfo(monkeypatch, cpuinfo)
    monkeypatch.setattr(llama_cpp, "_MAX_CPU_INFO_BYTES", cpuinfo.stat().st_size - 1)
    with pytest.raises(ValueError, match="exceeds the byte limit"):
        _OBSERVE_LINUX_CPU()


def test_llama_cpp_rejects_non_linux_cpu_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llama_cpp.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="requires Linux"):
        _OBSERVE_LINUX_CPU()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "is empty"),
        (b"\xff", "not UTF-8"),
    ],
)
def test_llama_cpp_rejects_invalid_cpuinfo_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    message: str,
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_bytes(payload)
    _set_linux_cpuinfo(monkeypatch, cpuinfo)

    with pytest.raises(ValueError, match=message):
        _OBSERVE_LINUX_CPU()


def test_llama_cpp_rejects_invalid_machine_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor: 0\n", encoding="utf-8")
    _set_linux_cpuinfo(monkeypatch, cpuinfo, machine="")

    with pytest.raises(ValueError, match="machine identity is invalid"):
        _OBSERVE_LINUX_CPU()


@pytest.mark.parametrize(
    ("ipv4", "ipv6", "message"),
    [
        ("", "", "IPv4 route table"),
        ("Iface Destination\neth0 short\n", "", "IPv4 route table"),
        (
            "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT\n",
            "short ipv6 row\n",
            "IPv6 route table",
        ),
    ],
)
def test_llama_cpp_rejects_malformed_route_tables(
    tmp_path: Path,
    ipv4: str,
    ipv6: str,
    message: str,
) -> None:
    ipv4_path = tmp_path / "route"
    ipv6_path = tmp_path / "ipv6_route"
    ipv4_path.write_text(ipv4, encoding="ascii")
    ipv6_path.write_text(ipv6, encoding="ascii")

    with pytest.raises(ValueError, match=message):
        _REQUIRE_ISOLATED_NETWORK_NAMESPACE(
            ipv4_route_path=ipv4_path,
            ipv6_route_path=ipv6_path,
        )


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"strict": True, "allow_network": True}, "disable network"),
        ({"strict": True, "container_image_digest": None}, "container image"),
        ({"strict": True, "artifact_identity_sha256": None}, "artifact identity"),
        ({"strict": True, "artifact_identity_sha256": "0" * 64}, "does not match"),
        ({"strict": True, "device_kind": "cuda"}, "CPU device"),
        ({"strict": True, "provider_state": None}, "runtime bindings"),
    ],
)
def test_llama_cpp_strict_open_rejects_missing_security_bindings(
    tmp_path: Path, replacement: dict[str, object], message: str
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    context = replace(context, **replacement)

    with pytest.raises((ValueError, LlamaCppExecutionError), match=message):
        LlamaCppProvider().open(spec, context)


def test_llama_cpp_strict_open_rejects_host_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.delenv("INVARLOCK_CONTAINER_EXECUTION", raising=False)
    monkeypatch.setattr(llama_cpp, "strict_container_boundary_present", lambda: False)

    with pytest.raises(ValueError, match="container boundary"):
        LlamaCppProvider().open(spec, context)


@pytest.mark.parametrize(
    ("runtime_image_digest", "message"),
    [
        (None, "canonical INVARLOCK_RUNTIME_IMAGE_DIGEST"),
        ("SHA256:" + "a" * 64, "canonical INVARLOCK_RUNTIME_IMAGE_DIGEST"),
        ("sha256:" + "b" * 64, "does not match"),
    ],
)
def test_llama_cpp_strict_open_authenticates_runtime_image_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime_image_digest: str | None,
    message: str,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    if runtime_image_digest is None:
        monkeypatch.delenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", raising=False)
    else:
        monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", runtime_image_digest)

    with pytest.raises(ValueError, match=message):
        LlamaCppProvider().open(spec, context)


@pytest.mark.parametrize(
    "runtime_image",
    [
        "",
        "invarlock-runtime:mutable",
        "invarlock-runtime@sha256:" + "b" * 64,
    ],
)
def test_llama_cpp_strict_open_authenticates_runtime_image_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime_image: str,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", runtime_image)

    with pytest.raises(ValueError, match="INVARLOCK_RUNTIME_IMAGE"):
        LlamaCppProvider().open(spec, context)


def test_llama_cpp_inspection_boundary_rejects_invalid_image_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", "")
    with pytest.raises(ValueError, match="canonical INVARLOCK_RUNTIME_IMAGE_DIGEST"):
        llama_cpp._require_inspection_container_boundary()  # noqa: SLF001

    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", _IMAGE_DIGEST)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", "mutable:latest")
    with pytest.raises(ValueError, match="INVARLOCK_RUNTIME_IMAGE"):
        llama_cpp._require_inspection_container_boundary()  # noqa: SLF001


def _use_route_tables(monkeypatch: pytest.MonkeyPatch, ipv4: Path, ipv6: Path) -> None:
    monkeypatch.setattr(
        llama_cpp,
        "_require_isolated_network_namespace",
        lambda: _REQUIRE_ISOLATED_NETWORK_NAMESPACE(
            ipv4_route_path=ipv4, ipv6_route_path=ipv6
        ),
    )


def _write_route_tables(
    root: Path, *, ipv4_interface: str | None, ipv6_interface: str | None
) -> tuple[Path, Path]:
    ipv4 = root / "route"
    ipv6 = root / "ipv6_route"
    header = "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT\n"
    row = ""
    if ipv4_interface is not None:
        row = f"{ipv4_interface} 00000000 00000000 0001 0 0 0 00000000 0 0 0\n"
    ipv4.write_text(header + row, encoding="ascii")
    ipv6_row = ""
    if ipv6_interface is not None:
        ipv6_row = (
            "00000000000000000000000000000001 80 "
            "00000000000000000000000000000000 00 "
            "00000000000000000000000000000000 "
            f"00000000 00000000 00000000 00000001 {ipv6_interface}\n"
        )
    ipv6.write_text(ipv6_row, encoding="ascii")
    return ipv4, ipv6


@pytest.mark.parametrize(
    ("ipv4_interface", "ipv6_interface"),
    [("eth0", None), (None, "eth0")],
)
def test_llama_cpp_strict_open_rejects_routable_network_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ipv4_interface: str | None,
    ipv6_interface: str | None,
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    ipv4, ipv6 = _write_route_tables(
        tmp_path, ipv4_interface=ipv4_interface, ipv6_interface=ipv6_interface
    )
    _use_route_tables(monkeypatch, ipv4, ipv6)

    with pytest.raises(ValueError, match="network-disabled container"):
        LlamaCppProvider().open(spec, context)


def test_llama_cpp_strict_open_accepts_loopback_only_network_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _bindings, context = _runtime_inputs(tmp_path)
    ipv4, ipv6 = _write_route_tables(tmp_path, ipv4_interface="lo", ipv6_interface="lo")
    ipv4.write_text(ipv4.read_text(encoding="ascii") + "\n", encoding="ascii")
    ipv6.write_text("\n" + ipv6.read_text(encoding="ascii"), encoding="ascii")
    _use_route_tables(monkeypatch, ipv4, ipv6)
    sentinel = object()
    monkeypatch.setattr(llama_cpp, "LlamaCppSession", lambda _config: sentinel)

    assert LlamaCppProvider().open(spec, context) is sentinel

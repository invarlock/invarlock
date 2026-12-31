"""The optional encoder must preserve existing evidence and scoring semantics."""

import json
import sys
from importlib.machinery import EXTENSION_SUFFIXES, ModuleSpec
from importlib.util import find_spec
from types import ModuleType

import pytest
from typer.testing import CliRunner

from invarlock import _evidence_pack_values as values
from invarlock.cli.app import app
from invarlock.evidence_pack_contract import canonical_json_bytes as encode
from invarlock.evidence_receipt import verify_signed_verification_receipt
from invarlock.workflows import diagnostics, functions, grading
from tests.attestations._support_acceptance import GOLDEN, REPO_ROOT

MODULE = "_invarlock_canonical"


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("INVARLOCK_NATIVE_CANONICAL", "1")
    monkeypatch.setattr(values, "_NATIVE", "1")
    clear = values._native_encoder.cache_clear
    clear()
    yield
    clear()


def _reference(value, newline):
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + ("\n" if newline else "")
    ).encode()


@pytest.fixture
def backend(enabled, monkeypatch):
    module = ModuleType(MODULE)
    module.__spec__ = ModuleSpec(MODULE, None, origin=MODULE + EXTENSION_SUFFIXES[0])
    module.API_VERSION = 1
    module.encode = _reference
    monkeypatch.setitem(sys.modules, MODULE, module)
    return module


def test_default_never_consults_optional_encoder(monkeypatch):
    monkeypatch.setattr(values, "_NATIVE", "0")
    monkeypatch.setattr(
        values, "_native_encoder", lambda: pytest.fail("loaded encoder")
    )
    assert encode(value={"a": 1}, newline=False) == b'{"a":1}'


def test_invalid_setting_is_rejected(enabled, monkeypatch):
    monkeypatch.setattr(values, "_NATIVE", "yes")
    with pytest.raises(values.NativeEncoderError):
        encode({})


@pytest.mark.parametrize("api", [True, 0, 2, "1"])
def test_encoder_api_is_versioned(backend, api):
    backend.API_VERSION = api
    with pytest.raises(values.NativeEncoderError):
        encode({})


def test_missing_or_non_binary_encoder_is_rejected(backend, monkeypatch):
    backend.__spec__.origin = MODULE + ".py"
    with pytest.raises(values.NativeEncoderError):
        encode({})
    monkeypatch.setitem(sys.modules, MODULE, None)
    with pytest.raises(values.NativeEncoderError):
        encode({})


def test_enabled_encoder_preserves_native_import_signing_guidance(backend, monkeypatch):
    monkeypatch.delenv("INVARLOCK_SIGNING_KEY", raising=False)
    request = REPO_ROOT / "examples" / "request.yaml"
    args = ["evaluate", str(request), "--preflight"]
    runner = CliRunner()

    missing = runner.invoke(app, args)
    assert missing.exit_code == 2, missing.output
    assert "--signing-key" in missing.stdout
    assert "--unsigned" not in missing.stdout

    unsigned = runner.invoke(app, [*args, "--unsigned"])
    assert unsigned.exit_code == 2, unsigned.output
    assert "--unsigned applies only to captured evaluation" in unsigned.stdout


def test_reference_frame_sizes_match_the_protocol():
    from invarlock.workflows import count_groups, wide_replies

    assert count_groups._EMPTY_FRAME == len(encode({"op": "count", "messages": []}))
    assert wide_replies._EMPTY_FRAME_BYTES == len(
        encode({"active": [], "cancelled": [], "done": []})
    )


def test_native_failure_during_verification_is_visible(backend, tmp_path, monkeypatch):
    from invarlock.cli import session_review

    def intermittent(value, newline):
        if value == "record":
            raise MemoryError("private diagnostic")
        return _reference(value, newline)

    def verify(*args, **kwargs):
        encode("record")
        pytest.fail("verification continued after the encoder failed")

    backend.encode = intermittent
    monkeypatch.setattr(session_review, "_verify_and_sign", verify)
    folder = tmp_path / "evidence"
    folder.mkdir()
    (folder / "workflow.json").write_bytes(b"{}")
    trust = tmp_path / "trust.json"
    trust.write_bytes(b"{}")
    result = CliRunner().invoke(
        app, ["verify", str(folder), "--trust-profile", str(trust), "--json"]
    )
    assert result.exit_code == 4
    assert json.loads(result.output) == {
        "verified": False,
        "error": "Native canonical encoder failed",
    }
    assert "private diagnostic" not in result.output


@pytest.mark.parametrize("error", [False, True])
def test_bad_probe_stops_cli_before_work(backend, tmp_path, error):
    def broken(value, newline):
        if error:
            raise OSError("private diagnostic")
        return b"{}\n"

    backend.encode = broken
    output = tmp_path / "review.html"
    result = CliRunner().invoke(
        app, ["verify", str(tmp_path), "--html", str(output), "--json"]
    )
    assert result.exit_code == 4
    message = json.loads(result.output)
    assert message["verified"] is False
    assert "encoder" in message["error"].lower()
    assert "private diagnostic" not in result.output
    assert not output.exists()


@pytest.mark.parametrize(
    "command,code", [("evaluate", 2), ("verify", 4), ("report", 4)]
)
def test_late_encoder_failure_still_emits_one_safe_error(
    backend, tmp_path, monkeypatch, command, code
):
    def intermittent(value, newline):
        if value == {"z": 1.0, "a": [True, None]}:
            return _reference(value, newline)
        raise MemoryError("private diagnostic")

    def operation(*args, **kwargs):
        encode("record")
        pytest.fail("operation continued after encoder failure")

    backend.encode = intermittent
    if command == "evaluate":
        # Exercise setup's real JSON response path, including its error output.
        cases = REPO_ROOT / "examples" / "answer-capture" / "cases.json"
        assert cases.is_file()
        args = ["--freeze-cases", str(cases)]
    else:
        target = (
            "invarlock.cli.verification_workflow.execute_verification"
            if command == "verify"
            else "invarlock.evidence_reporting.render_evidence"
        )
        monkeypatch.setattr(target, operation)
        args = [str(tmp_path)]
    result = CliRunner().invoke(app, [command, *args, "--json"])
    assert result.exit_code == code, result.output
    assert json.loads(result.output) == {
        "verified": False,
        "error": "Native canonical encoder failed",
    }
    assert "private diagnostic" not in result.output


def test_failure_after_probe_is_not_an_incorrect_answer(backend):
    expected = {"answer": "a"}
    rule = {"kind": "structured", "expected": expected, "unordered": []}
    valid = r'{"answer":"\u0061"}'
    invalid = r'{"answer":"\ud800"}'
    failed = False

    def intermittent(value, newline):
        if failed and value == expected:
            raise MemoryError
        return _reference(value, newline)

    backend.encode = intermittent
    assert grading.grade(rule, valid, {}) == 1
    assert grading.grade(rule, invalid, {}) == 0
    assert diagnostics._json_issues(rule, invalid) == ["invalid_json"]
    failed = True
    with pytest.raises(values.NativeEncoderError):
        grading.grade(rule, valid, {})
    with pytest.raises(values.NativeEncoderError):
        diagnostics._json_issues(rule, valid)


def test_encoder_failure_is_not_a_denied_function(backend):
    call = {"call": "lookup", "arguments": {}}
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    tools = {"functions": [{"function": {"name": "lookup", "parameters": schema}}]}
    failed = False

    def intermittent(value, newline):
        if failed and value == call:
            raise MemoryError
        return _reference(value, newline)

    backend.encode = intermittent
    assert functions._arguments(tools, call)
    failed = True
    with pytest.raises(values.NativeEncoderError):
        functions._arguments(tools, call)


def test_invalid_result_after_probe_is_rejected(backend):
    backend.encode = lambda obj, nl: 0 if obj == "bad" else _reference(obj, nl)
    with pytest.raises(values.NativeEncoderError):
        encode("bad")


def test_surrogate_uses_the_reference_error(backend):
    with pytest.raises(values.EvidencePackError, match="not canonical JSON"):
        encode("\ud800")


def test_encoding_failure_on_valid_unicode_is_operational(backend):
    def broken(value, newline):
        if value == {"name": "Zoë"}:
            raise UnicodeEncodeError("ascii", "ë", 0, 1, "private diagnostic")
        return _reference(value, newline)

    backend.encode = broken
    with pytest.raises(
        values.NativeEncoderError, match="^Native canonical encoder failed$"
    ):
        encode({"name": "Zoë"})


def test_fallback_preserves_reference_api_and_errors(enabled, monkeypatch):
    def decline(value, newline):
        assert type(newline) is bool
        return None

    class Option:
        calls = 0

        def __bool__(self):
            self.calls += 1
            raise ValueError("invalid newline")

    monkeypatch.setattr(values, "_native_encoder", lambda: decline)
    option = Option()
    with pytest.raises(values.EvidencePackError, match="invalid newline"):
        encode({}, newline=option)
    assert option.calls == 1
    assert encode(value={1: (True, None)}, newline=False) == b'{"1":[true,null]}'
    assert encode(value=[-0.0, 2**64]) == b"[-0.0,18446744073709551616]\n"
    for bad in ({"a": float("nan")}, float("inf"), b"binary", "\ud800"):
        with pytest.raises(values.EvidencePackError):
            encode(bad)


def test_installed_encoder_preserves_bytes_and_historical_receipt(enabled):
    if find_spec(MODULE) is None:
        pytest.skip("optional native canonical encoder is not installed")
    native = values._native_encoder()
    for value in (
        [-0.0, 5e-324, 1.25e30, -(2**63), 2**63 - 1],
        {"\U00010000": "雪", "\ue000": "é", "x": "a" * 511 + '"\\\n'},
        ["a" * width + chr(c) for width in range(16) for c in range(32)],
    ):
        for newline in (True, False):
            assert native(value, newline) == _reference(value, newline)
    for value in (2**64, {1: "int key"}, "\n" * 4096):
        assert encode(value=value) == _reference(value, True)
    with pytest.raises(values.EvidencePackError):
        encode("\ud800")

    pins = json.loads((GOLDEN / "technical-anchors.json").read_bytes())
    result = verify_signed_verification_receipt(
        GOLDEN / "verification.receipt.json",
        GOLDEN / "evidence",
        policy_path=GOLDEN / "evaluated-policy.json",
        expected_artifact_digests=pins["artifact_digests"],
        expected_schedule_digest=pins["schedule_digest"],
        expected_runtime_digests=pins["runtime_digests"],
        expected_pack_signer_fingerprint=pins["evidence_signer_fingerprint"],
        expected_verifier_identity=pins["verifier_identity"],
        expected_verifier_fingerprint=pins["verifier_fingerprint"],
    )
    assert result.ok is True


def test_installed_encoder_declines_over_limit_values_without_changing_bytes(enabled):
    if find_spec(MODULE) is None:
        pytest.skip("optional native encoder is not installed")
    native = values._native_encoder()
    nested = "item"
    for _ in range(32):
        nested = [nested]
    keys = {str(i): i for i in range(32_768)}
    for at_limit, over in ((nested, [nested]), (keys, {**keys, "extra": 1})):
        for newline in (True, False):
            assert native(at_limit, newline) == _reference(at_limit, newline)
            assert native(over, newline) is None
            assert encode(over, newline=newline) == _reference(over, newline)
    recursive = []
    recursive.append(recursive)
    assert native(recursive, True) is None
    with pytest.raises(values.EvidencePackError, match="Circular reference"):
        encode(recursive)

"""Verifier-replayable scorer extension boundary.

This module defines the boundary for optional deterministic text scorers. An
authorized extension receives authenticated per-record facts and returns finite
per-record values. Network services, external models and externally assigned
ratings are outside this extension boundary. The native judge scorer uses its
own retained-measurement contract.

Extensions do not define aggregate or direction semantics.  Every replayed
record value is a finite unit-interval score where higher is better, and core
computes the arithmetic mean.  The paired evaluator can therefore apply one
generic percentage-point delta policy without importing a metric catalog.

Installing an extension authorizes its Python code to execute.  The registry
therefore discovers installed extensions only when third-party plugins are
explicitly enabled, while still validating the extension's identity, ABI,
configuration schema, configuration digest, replay compatibility, and output.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, cast

from jsonschema import Draft202012Validator

from invarlock._schema_diagnostics import schema_issue
from invarlock.core._scorer_contracts import (
    _INPUT_KINDS,
    CANONICAL_BUILTIN_ACCEPTANCE_METRICS,
    MAX_SCORER_CONFIGURATION_BYTES,
    SCORER_AGGREGATION,
    SCORER_AUTHENTICATED_FACTS,
    SCORER_DIRECTION,
    SCORER_EXTENSION_ABI_VERSION,
    SCORER_EXTENSION_BINDING_FORMAT,
    SCORER_EXTENSION_DESCRIPTOR_FORMAT,
    SCORER_EXTENSION_RESULT_FORMAT,
    SCORER_RECORD_VALUE_SEMANTICS,
    SCORER_REPLAY_MODE,
    SCORER_REPLAY_OUTPUT_KIND,
    AuthenticatedScorerRecord,
    ScorerExtensionBinding,
    ScorerExtensionDescriptor,
    ScorerExtensionError,
    ScorerExtensionResult,
    ScorerRecordResult,
    ScorerReplayRequest,
    VerifierReplayScorer,
    _canonical_json_bytes,
    _freeze_json,
    _require_name,
    _require_name_tuple,
    _require_scorer_id,
    _sha256,
    _thaw_json,
    build_scorer_binding,
    build_scorer_result,
    canonical_scorer_binding_json,
    canonical_scorer_descriptor_json,
    canonical_scorer_result_json,
    decode_scorer_binding,
    scorer_binding_payload,
    scorer_configuration_schema_sha256,
    scorer_descriptor_payload,
    scorer_descriptor_sha256,
    scorer_record_results_sha256,
    scorer_result_payload,
)
from invarlock.runtime_security import third_party_plugins_allowed

SCORER_EXTENSION_ENTRY_POINT_GROUP = "invarlock.scorers"


@dataclass(frozen=True)
class _EntryPointInfo:
    scorer_id: str
    module: str
    class_name: str
    entry_point: EntryPoint


@dataclass(frozen=True)
class _LoadedScorer:
    scorer: VerifierReplayScorer
    descriptor: ScorerExtensionDescriptor
    configuration_schema_json: bytes


def _select_scorer_entry_points(values: Any) -> list[EntryPoint]:
    return list(values.select(group=SCORER_EXTENSION_ENTRY_POINT_GROUP))


def _verified_descriptor(
    scorer_id: str, descriptor_function: Callable[[], object]
) -> ScorerExtensionDescriptor:
    first_descriptor = descriptor_function()
    second_descriptor = descriptor_function()
    if not isinstance(first_descriptor, ScorerExtensionDescriptor) or not isinstance(
        second_descriptor, ScorerExtensionDescriptor
    ):
        raise TypeError("descriptor must return ScorerExtensionDescriptor")
    first_descriptor_json = canonical_scorer_descriptor_json(first_descriptor)
    if first_descriptor_json != canonical_scorer_descriptor_json(second_descriptor):
        raise TypeError("scorer descriptor is nondeterministic")
    if first_descriptor.scorer_id != scorer_id:
        raise TypeError(
            "scorer descriptor ID does not match entry-point or authorized ID"
        )
    return first_descriptor


def _verified_schema(
    descriptor: ScorerExtensionDescriptor, schema_function: Callable[[], object]
) -> bytes:
    first_schema = schema_function()
    second_schema = schema_function()
    if not isinstance(first_schema, Mapping) or not isinstance(second_schema, Mapping):
        raise TypeError("configuration_schema must return a JSON object")
    first_schema_frozen = _freeze_json(first_schema, field_name="configuration schema")
    second_schema_frozen = _freeze_json(
        second_schema, field_name="configuration schema"
    )
    first_schema_json = _canonical_json_bytes(first_schema_frozen)
    if first_schema_json != _canonical_json_bytes(second_schema_frozen):
        raise TypeError("scorer configuration schema is nondeterministic")
    if _sha256(first_schema_json) != descriptor.configuration_schema_sha256:
        raise TypeError("configuration schema does not match descriptor digest")
    schema_payload = json.loads(first_schema_json)
    if not isinstance(schema_payload, dict):
        raise TypeError("configuration schema must decode to an object")
    Draft202012Validator.check_schema(schema_payload)
    return first_schema_json


class ScorerExtensionRegistry:
    """Lazy registry for explicitly authorized installed scorer extensions."""

    def __init__(
        self,
        *,
        allow_installed: bool | None = None,
        authorized: Sequence[VerifierReplayScorer] = (),
    ) -> None:
        self._allow_installed = (
            third_party_plugins_allowed()
            if allow_installed is None
            else allow_installed
        )
        self._entries: dict[str, _EntryPointInfo] = {}
        self._authorized: dict[str, VerifierReplayScorer] = {}
        for scorer in authorized:
            descriptor = scorer.descriptor()
            if not isinstance(descriptor, ScorerExtensionDescriptor):
                raise ScorerExtensionError(
                    "authorized scorer descriptor must be a ScorerExtensionDescriptor"
                )
            if descriptor.scorer_id in self._authorized:
                raise ScorerExtensionError(
                    f"duplicate scorer extension ID: {descriptor.scorer_id}"
                )
            self._authorized[descriptor.scorer_id] = scorer
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self._discover()
            self._initialized = True

    def _discover(self) -> None:
        if not self._allow_installed:
            return
        try:
            candidates = _select_scorer_entry_points(entry_points())
        except Exception as exc:
            raise ScorerExtensionError(
                f"scorer extension discovery failed: {exc}"
            ) from exc
        for candidate in candidates:
            scorer_id = _require_scorer_id(
                candidate.name, field_name="entry-point name"
            )
            if scorer_id in self._entries:
                raise ScorerExtensionError(
                    f"duplicate scorer extension ID: {scorer_id}"
                )
            value = getattr(candidate, "value", None)
            if not isinstance(value, str):
                raise ScorerExtensionError(
                    f"scorer extension {scorer_id!r} has a non-string entry point"
                )
            module, separator, class_name = value.partition(":")
            if not module or separator != ":" or not class_name or ":" in class_name:
                raise ScorerExtensionError(
                    f"scorer extension {scorer_id!r} has a malformed entry point"
                )
            self._entries[scorer_id] = _EntryPointInfo(
                scorer_id=scorer_id,
                module=module,
                class_name=class_name,
                entry_point=candidate,
            )

    def list_scorers(self) -> tuple[str, ...]:
        """List shipped and installed extension IDs without loading external code."""

        from invarlock.core.builtin_scorers import BUILTIN_SCORER_IDS

        self._ensure_initialized()
        return tuple(sorted({*BUILTIN_SCORER_IDS, *self._entries, *self._authorized}))

    def _load(self, scorer_id: str) -> _LoadedScorer:
        from invarlock.core.builtin_scorers import BUILTIN_SCORER_IDS, BuiltinScorer

        self._ensure_initialized()
        entry = self._entries.get(scorer_id)
        authorized = self._authorized.get(scorer_id)
        if scorer_id in BUILTIN_SCORER_IDS:
            if entry is not None or authorized is not None:
                raise ScorerExtensionError("a shipped scorer cannot be shadowed")
            authorized = BuiltinScorer(scorer_id.split(".", 1)[1])
        if entry is None and authorized is None:
            raise ScorerExtensionError(
                f"required scorer extension {scorer_id!r} is not installed or enabled"
            )
        try:
            if authorized is not None:
                instance = authorized
            else:
                assert entry is not None
                scorer_class = entry.entry_point.load()
                if not isinstance(scorer_class, type):
                    raise TypeError("entry point must resolve to a scorer class")
                module = importlib.import_module(scorer_class.__module__)
                module_abi = getattr(module, "INVARLOCK_SCORER_EXTENSION_ABI", None)
                if module_abi != SCORER_EXTENSION_ABI_VERSION:
                    raise TypeError(
                        f"module ABI {module_abi!r} does not match "
                        f"{SCORER_EXTENSION_ABI_VERSION!r}"
                    )
                instance = scorer_class()
            if getattr(instance, "abi_version", None) != SCORER_EXTENSION_ABI_VERSION:
                raise TypeError("scorer instance ABI does not match core")
            descriptor_method = getattr(instance, "descriptor", None)
            schema_method = getattr(instance, "configuration_schema", None)
            replay_method = getattr(instance, "replay", None)
            if not all(
                callable(method)
                for method in (descriptor_method, schema_method, replay_method)
            ):
                raise TypeError(
                    "scorer must implement descriptor, configuration_schema, and replay"
                )
            descriptor_function = cast(Callable[[], object], descriptor_method)
            schema_function = cast(Callable[[], object], schema_method)
            descriptor = _verified_descriptor(scorer_id, descriptor_function)
            schema_json = _verified_schema(descriptor, schema_function)
        except Exception as exc:
            if isinstance(exc, ScorerExtensionError):
                raise
            raise ScorerExtensionError(
                f"failed to load scorer extension {scorer_id!r}: {exc}"
            ) from exc
        return _LoadedScorer(
            scorer=instance,
            descriptor=descriptor,
            configuration_schema_json=schema_json,
        )

    @staticmethod
    def _validate_binding_contract(
        loaded: _LoadedScorer,
        *,
        binding: ScorerExtensionBinding,
        task: str,
        input_kinds: tuple[str, ...],
        output_kind: str,
    ) -> None:
        descriptor = loaded.descriptor
        if (
            binding.scorer_id != descriptor.scorer_id
            or binding.scorer_version != descriptor.scorer_version
            or binding.descriptor_sha256 != scorer_descriptor_sha256(descriptor)
            or binding.scorer_abi != descriptor.scorer_abi
        ):
            raise ScorerExtensionError(
                "scorer binding does not match the installed descriptor"
            )
        if task not in descriptor.supported_tasks:
            raise ScorerExtensionError(f"scorer does not support task {task!r}")
        if not set(input_kinds).issubset(descriptor.supported_input_kinds):
            raise ScorerExtensionError(
                "scorer does not support the request input kinds"
            )
        if output_kind not in descriptor.supported_output_kinds:
            raise ScorerExtensionError(
                f"scorer does not support output kind {output_kind!r}"
            )
        schema_payload = json.loads(loaded.configuration_schema_json)
        if schema_payload.get("type") != "object":
            raise ScorerExtensionError(
                "scorer configuration schema must describe a JSON object"
            )
        configuration = _thaw_json(binding.configuration)
        issue = schema_issue(
            configuration,
            schema_payload,
            "scorer configuration violates its bound schema",
        )
        if issue:
            raise ScorerExtensionError(issue)

    @staticmethod
    def _validate_request(loaded: _LoadedScorer, request: ScorerReplayRequest) -> None:
        ScorerExtensionRegistry._validate_binding_contract(
            loaded,
            binding=request.binding,
            task=request.task,
            input_kinds=request.input_kinds,
            output_kind=request.output_kind,
        )
        for record in request.records:
            missing = set(loaded.descriptor.required_facts) - set(record.facts)
            if missing:
                raise ScorerExtensionError(
                    f"record {record.record_id!r} lacks required fact "
                    f"{sorted(missing)[0]!r}"
                )

    def validate_binding(
        self,
        binding: ScorerExtensionBinding,
        *,
        task: str,
        input_kinds: tuple[str, ...],
        output_kind: str,
    ) -> None:
        """Qualify one exact installed binding without replaying record facts."""

        if not isinstance(binding, ScorerExtensionBinding):
            raise ScorerExtensionError("binding must be a ScorerExtensionBinding")
        _require_name(task, field_name="task")
        _require_name_tuple(
            input_kinds,
            field_name="input_kinds",
            allowed=_INPUT_KINDS,
        )
        _require_name(output_kind, field_name="output_kind")
        loaded = self._load(binding.scorer_id)
        self._validate_binding_contract(
            loaded,
            binding=binding,
            task=task,
            input_kinds=input_kinds,
            output_kind=output_kind,
        )

    @staticmethod
    def _validate_result(
        result: object,
        *,
        request: ScorerReplayRequest,
    ) -> ScorerExtensionResult:
        if not isinstance(result, ScorerExtensionResult):
            raise ScorerExtensionError(
                "scorer replay must return ScorerExtensionResult"
            )
        binding = request.binding
        if (
            result.scorer_id != binding.scorer_id
            or result.scorer_version != binding.scorer_version
            or result.descriptor_sha256 != binding.descriptor_sha256
            or result.configuration_sha256 != binding.configuration_sha256
            or result.schedule_sha256 != request.schedule_sha256
            or result.source_records_sha256 != request.source_records_sha256
        ):
            raise ScorerExtensionError(
                "scorer result does not match its replay request"
            )
        expected_pairing = tuple(
            (record.record_id, record.input_sha256) for record in request.records
        )
        observed_pairing = tuple(
            (record.record_id, record.input_sha256) for record in result.record_results
        )
        if observed_pairing != expected_pairing:
            raise ScorerExtensionError(
                "scorer result pairing does not match authenticated records"
            )
        return result

    def replay(self, request: ScorerReplayRequest) -> ScorerExtensionResult:
        """Replay twice and accept only an exact, valid deterministic result."""

        if not isinstance(request, ScorerReplayRequest):
            raise ScorerExtensionError("request must be a ScorerReplayRequest")
        loaded = self._load(request.binding.scorer_id)
        self._validate_request(loaded, request)
        try:
            first = self._validate_result(
                loaded.scorer.replay(request), request=request
            )
            second = self._validate_result(
                loaded.scorer.replay(request), request=request
            )
        except ScorerExtensionError:
            raise
        except Exception as exc:
            raise ScorerExtensionError(f"scorer replay failed closed: {exc}") from exc
        if canonical_scorer_result_json(first) != canonical_scorer_result_json(second):
            raise ScorerExtensionError("scorer replay is nondeterministic")
        current_descriptor = loaded.scorer.descriptor()
        if not isinstance(
            current_descriptor, ScorerExtensionDescriptor
        ) or canonical_scorer_descriptor_json(
            current_descriptor
        ) != canonical_scorer_descriptor_json(loaded.descriptor):
            raise ScorerExtensionError("scorer descriptor changed during replay")
        return first


__all__ = [
    "AuthenticatedScorerRecord",
    "CANONICAL_BUILTIN_ACCEPTANCE_METRICS",
    "MAX_SCORER_CONFIGURATION_BYTES",
    "SCORER_EXTENSION_ABI_VERSION",
    "SCORER_EXTENSION_BINDING_FORMAT",
    "SCORER_EXTENSION_DESCRIPTOR_FORMAT",
    "SCORER_EXTENSION_ENTRY_POINT_GROUP",
    "SCORER_EXTENSION_RESULT_FORMAT",
    "SCORER_AGGREGATION",
    "SCORER_AUTHENTICATED_FACTS",
    "SCORER_DIRECTION",
    "SCORER_RECORD_VALUE_SEMANTICS",
    "SCORER_REPLAY_MODE",
    "SCORER_REPLAY_OUTPUT_KIND",
    "ScorerExtensionBinding",
    "ScorerExtensionDescriptor",
    "ScorerExtensionError",
    "ScorerExtensionRegistry",
    "ScorerExtensionResult",
    "ScorerRecordResult",
    "ScorerReplayRequest",
    "VerifierReplayScorer",
    "build_scorer_binding",
    "build_scorer_result",
    "canonical_scorer_binding_json",
    "canonical_scorer_descriptor_json",
    "canonical_scorer_result_json",
    "decode_scorer_binding",
    "scorer_binding_payload",
    "scorer_configuration_schema_sha256",
    "scorer_descriptor_payload",
    "scorer_descriptor_sha256",
    "scorer_record_results_sha256",
    "scorer_result_payload",
]

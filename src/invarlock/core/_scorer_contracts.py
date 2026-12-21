"""Immutable scorer descriptors, bindings and authenticated replay data."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from invarlock._numeric import finite_float

SCORER_EXTENSION_ABI_VERSION = "1"
SCORER_EXTENSION_DESCRIPTOR_FORMAT = "invarlock/scorer-extension-descriptor-v1"
SCORER_EXTENSION_BINDING_FORMAT = "invarlock/scorer-extension-binding-v1"
SCORER_EXTENSION_RESULT_FORMAT = "invarlock/scorer-extension-result-v1"
SCORER_REPLAY_MODE = "authenticated_record_facts"
SCORER_RECORD_VALUE_SEMANTICS = "unit_interval_score"
SCORER_AGGREGATION = "arithmetic_mean"
SCORER_DIRECTION = "higher_is_better"
SCORER_REPLAY_OUTPUT_KIND = "text"
MAX_SCORER_CONFIGURATION_BYTES = 64 * 1024

# These metrics are implemented and replayed by core.  They are intentionally
# not entry points and cannot be shadowed by an extension.
CANONICAL_BUILTIN_ACCEPTANCE_METRICS = frozenset(
    {"exact_match", "normalized_nll_per_utf8_byte"}
)

_SCORER_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}(?:\.[a-z][a-z0-9_]{0,63})+$")
_VERSION = re.compile(r"^(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)$")
_CANONICAL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_INPUT_KINDS = frozenset({"text", "content"})
SCORER_AUTHENTICATED_FACTS = frozenset(
    {"expected_output", "output_text", "output_sha256"}
)


class ScorerExtensionError(ValueError):
    """Raised when an optional scorer cannot be trusted for replay."""


def _require_scorer_id(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or _SCORER_ID.fullmatch(value) is None:
        raise ScorerExtensionError(
            f"{field_name} must be a dotted canonical scorer identifier"
        )
    if value in CANONICAL_BUILTIN_ACCEPTANCE_METRICS:
        raise ScorerExtensionError(f"{field_name} cannot shadow a built-in metric")
    return value


def _require_version(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or _VERSION.fullmatch(value) is None:
        raise ScorerExtensionError(f"{field_name} must be a stable major.minor.patch")
    return value


def _require_sha256(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ScorerExtensionError(f"{field_name} must be a lowercase sha256 digest")
    return value


def _require_name(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or _CANONICAL_NAME.fullmatch(value) is None:
        raise ScorerExtensionError(f"{field_name} must be a canonical identifier")
    return value


def _require_name_tuple(
    value: object,
    *,
    field_name: str,
    allowed: frozenset[str] | None = None,
) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not value:
        raise ScorerExtensionError(f"{field_name} must be a non-empty tuple")
    if len(value) != len(set(value)):
        raise ScorerExtensionError(f"{field_name} must not contain duplicates")
    for item in value:
        _require_name(item, field_name=f"{field_name} entry")
        if allowed is not None and item not in allowed:
            raise ScorerExtensionError(
                f"{field_name} contains unsupported value {item!r}"
            )
    return value


def _finite_number(value: object, *, field_name: str) -> float:
    normalized = finite_float(value)
    if normalized is None:
        raise ScorerExtensionError(f"{field_name} must be a finite number")
    return 0.0 if normalized == 0.0 else normalized


def _unit_interval_score(value: object, *, field_name: str) -> float:
    normalized = _finite_number(value, field_name=field_name)
    if normalized < 0.0 or normalized > 1.0:
        raise ScorerExtensionError(f"{field_name} must be between zero and one")
    return normalized


def _freeze_json(value: object, *, field_name: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScorerExtensionError(f"{field_name} contains a non-finite number")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ScorerExtensionError(f"{field_name} contains a non-string key")
            frozen[key] = _freeze_json(item, field_name=f"{field_name}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, field_name=f"{field_name}[{index}]")
            for index, item in enumerate(value)
        )
    raise ScorerExtensionError(
        f"{field_name} contains non-JSON value {type(value).__name__}"
    )


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            _thaw_json(value),
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ScorerExtensionError("value is not canonical JSON") from exc


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class ScorerExtensionDescriptor:
    """Stable capabilities and trust constraints declared by one scorer."""

    scorer_id: str
    scorer_version: str
    supported_tasks: tuple[str, ...]
    supported_input_kinds: tuple[str, ...]
    supported_output_kinds: tuple[str, ...]
    required_facts: tuple[str, ...]
    configuration_schema_sha256: str
    replay_mode: str = SCORER_REPLAY_MODE
    record_value_semantics: str = SCORER_RECORD_VALUE_SEMANTICS
    aggregation: str = SCORER_AGGREGATION
    direction: str = SCORER_DIRECTION
    uses_network: bool = False
    uses_external_model: bool = False
    uses_human_judgment: bool = False
    format_version: str = field(default=SCORER_EXTENSION_DESCRIPTOR_FORMAT, init=False)
    scorer_abi: str = field(default=SCORER_EXTENSION_ABI_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_scorer_id(self.scorer_id, field_name="scorer_id")
        _require_version(self.scorer_version, field_name="scorer_version")
        _require_name_tuple(self.supported_tasks, field_name="supported_tasks")
        _require_name_tuple(
            self.supported_input_kinds,
            field_name="supported_input_kinds",
            allowed=_INPUT_KINDS,
        )
        _require_name_tuple(
            self.supported_output_kinds, field_name="supported_output_kinds"
        )
        _require_name_tuple(self.required_facts, field_name="required_facts")
        if frozenset(self.required_facts) != SCORER_AUTHENTICATED_FACTS:
            raise ScorerExtensionError(
                "v1 scorer extensions must require exactly expected_output, "
                "output_text, and output_sha256"
            )
        _require_sha256(
            self.configuration_schema_sha256,
            field_name="configuration_schema_sha256",
        )
        if self.replay_mode != SCORER_REPLAY_MODE:
            raise ScorerExtensionError(
                "extension scorers must replay authenticated per-record facts"
            )
        if (
            self.record_value_semantics != SCORER_RECORD_VALUE_SEMANTICS
            or self.aggregation != SCORER_AGGREGATION
            or self.direction != SCORER_DIRECTION
        ):
            raise ScorerExtensionError(
                "extension scorers must return higher-is-better unit-interval "
                "record scores aggregated by the core arithmetic mean"
            )
        if (
            self.uses_network is not False
            or self.uses_external_model is not False
            or self.uses_human_judgment is not False
        ):
            raise ScorerExtensionError(
                "network services, external models, and externally assigned ratings "
                "are not eligible for deterministic extension replay"
            )


def scorer_descriptor_payload(
    descriptor: ScorerExtensionDescriptor,
) -> dict[str, object]:
    """Return the canonical public descriptor mapping."""

    if not isinstance(descriptor, ScorerExtensionDescriptor):
        raise ScorerExtensionError("descriptor must be a ScorerExtensionDescriptor")
    return {
        "configuration_schema_sha256": descriptor.configuration_schema_sha256,
        "direction": descriptor.direction,
        "format_version": descriptor.format_version,
        "aggregation": descriptor.aggregation,
        "replay_mode": descriptor.replay_mode,
        "record_value_semantics": descriptor.record_value_semantics,
        "required_facts": list(descriptor.required_facts),
        "scorer_abi": descriptor.scorer_abi,
        "scorer_id": descriptor.scorer_id,
        "scorer_version": descriptor.scorer_version,
        "supported_input_kinds": list(descriptor.supported_input_kinds),
        "supported_output_kinds": list(descriptor.supported_output_kinds),
        "supported_tasks": list(descriptor.supported_tasks),
        "uses_external_model": descriptor.uses_external_model,
        "uses_human_judgment": descriptor.uses_human_judgment,
        "uses_network": descriptor.uses_network,
    }


def canonical_scorer_descriptor_json(
    descriptor: ScorerExtensionDescriptor,
) -> bytes:
    """Encode the descriptor used for identity and evidence binding."""

    return _canonical_json_bytes(scorer_descriptor_payload(descriptor))


def scorer_descriptor_sha256(descriptor: ScorerExtensionDescriptor) -> str:
    return _sha256(canonical_scorer_descriptor_json(descriptor))


def scorer_configuration_schema_sha256(schema: Mapping[str, object]) -> str:
    """Return the canonical digest of one JSON Schema object."""

    if not isinstance(schema, Mapping):
        raise ScorerExtensionError("configuration schema must be a JSON object")
    frozen = _freeze_json(schema, field_name="configuration schema")
    assert isinstance(frozen, Mapping)
    return _sha256(_canonical_json_bytes(frozen))


@dataclass(frozen=True)
class ScorerExtensionBinding:
    """Authenticated algorithm and configuration selected by a request."""

    scorer_id: str
    scorer_version: str
    descriptor_sha256: str
    configuration: Mapping[str, object]
    configuration_sha256: str
    format_version: str = field(default=SCORER_EXTENSION_BINDING_FORMAT, init=False)
    scorer_abi: str = field(default=SCORER_EXTENSION_ABI_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_scorer_id(self.scorer_id, field_name="scorer_id")
        _require_version(self.scorer_version, field_name="scorer_version")
        _require_sha256(self.descriptor_sha256, field_name="descriptor_sha256")
        if not isinstance(self.configuration, Mapping):
            raise ScorerExtensionError("configuration must be a JSON object")
        frozen = _freeze_json(self.configuration, field_name="configuration")
        assert isinstance(frozen, Mapping)
        object.__setattr__(self, "configuration", frozen)
        encoded = _canonical_json_bytes(frozen)
        if len(encoded) > MAX_SCORER_CONFIGURATION_BYTES:
            raise ScorerExtensionError(
                "configuration exceeds the 65536-byte size limit"
            )
        _require_sha256(self.configuration_sha256, field_name="configuration_sha256")
        if self.configuration_sha256 != _sha256(encoded):
            raise ScorerExtensionError(
                "configuration_sha256 does not match canonical configuration"
            )


def build_scorer_binding(
    descriptor: ScorerExtensionDescriptor,
    configuration: Mapping[str, object],
) -> ScorerExtensionBinding:
    """Bind one concrete configuration to an exact extension descriptor."""

    frozen = _freeze_json(configuration, field_name="configuration")
    if not isinstance(frozen, Mapping):
        raise ScorerExtensionError("configuration must be a JSON object")
    return ScorerExtensionBinding(
        scorer_id=descriptor.scorer_id,
        scorer_version=descriptor.scorer_version,
        descriptor_sha256=scorer_descriptor_sha256(descriptor),
        configuration=frozen,
        configuration_sha256=_sha256(_canonical_json_bytes(frozen)),
    )


def decode_scorer_binding(value: object) -> ScorerExtensionBinding:
    """Decode one closed binding from an authenticated request or policy."""

    if not isinstance(value, Mapping):
        raise ScorerExtensionError("scorer extension binding must be a JSON object")
    expected = {
        "format_version",
        "scorer_abi",
        "scorer_id",
        "scorer_version",
        "descriptor_sha256",
        "configuration",
        "configuration_sha256",
    }
    if set(value) != expected:
        raise ScorerExtensionError("scorer extension binding fields are invalid")
    if value.get("format_version") != SCORER_EXTENSION_BINDING_FORMAT:
        raise ScorerExtensionError("scorer extension binding format is invalid")
    if value.get("scorer_abi") != SCORER_EXTENSION_ABI_VERSION:
        raise ScorerExtensionError("scorer extension binding ABI is invalid")
    configuration = value.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ScorerExtensionError("scorer extension configuration must be an object")
    return ScorerExtensionBinding(
        scorer_id=value.get("scorer_id"),  # type: ignore[arg-type]
        scorer_version=value.get("scorer_version"),  # type: ignore[arg-type]
        descriptor_sha256=value.get("descriptor_sha256"),  # type: ignore[arg-type]
        configuration=configuration,
        configuration_sha256=value.get("configuration_sha256"),  # type: ignore[arg-type]
    )


def scorer_binding_payload(binding: ScorerExtensionBinding) -> dict[str, object]:
    if not isinstance(binding, ScorerExtensionBinding):
        raise ScorerExtensionError("binding must be a ScorerExtensionBinding")
    configuration = _thaw_json(binding.configuration)
    assert isinstance(configuration, dict)
    return {
        "configuration": configuration,
        "configuration_sha256": binding.configuration_sha256,
        "descriptor_sha256": binding.descriptor_sha256,
        "format_version": binding.format_version,
        "scorer_abi": binding.scorer_abi,
        "scorer_id": binding.scorer_id,
        "scorer_version": binding.scorer_version,
    }


def canonical_scorer_binding_json(binding: ScorerExtensionBinding) -> bytes:
    return _canonical_json_bytes(scorer_binding_payload(binding))


@dataclass(frozen=True)
class AuthenticatedScorerRecord:
    """One ordered record and the facts authenticated by the evidence pack."""

    record_id: str
    input_sha256: str
    facts: Mapping[str, object]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.record_id, str)
            or not self.record_id
            or self.record_id != self.record_id.strip()
            or any(ord(character) < 32 for character in self.record_id)
        ):
            raise ScorerExtensionError("record_id must be a non-empty safe string")
        _require_sha256(self.input_sha256, field_name="input_sha256")
        if not isinstance(self.facts, Mapping):
            raise ScorerExtensionError("facts must be a JSON object")
        frozen = _freeze_json(self.facts, field_name=f"facts for {self.record_id!r}")
        assert isinstance(frozen, Mapping)
        for fact_name in frozen:
            _require_name(fact_name, field_name="fact name")
        if frozenset(frozen) != SCORER_AUTHENTICATED_FACTS:
            raise ScorerExtensionError(
                "authenticated scorer facts must contain exactly expected_output, "
                "output_text, and output_sha256"
            )
        expected_output = frozen.get("expected_output")
        output_text = frozen.get("output_text")
        output_sha256 = frozen.get("output_sha256")
        if not isinstance(expected_output, str) or not isinstance(output_text, str):
            raise ScorerExtensionError(
                "authenticated scorer expected_output and output_text must be strings"
            )
        digest = _require_sha256(output_sha256, field_name="output_sha256")
        if hashlib.sha256(output_text.encode("utf-8")).hexdigest() != digest:
            raise ScorerExtensionError(
                "authenticated scorer output_sha256 does not match output_text"
            )
        object.__setattr__(self, "facts", frozen)


def _source_record_payload(record: AuthenticatedScorerRecord) -> dict[str, object]:
    facts = _thaw_json(record.facts)
    assert isinstance(facts, dict)
    return {
        "facts": facts,
        "input_sha256": record.input_sha256,
        "record_id": record.record_id,
    }


@dataclass(frozen=True)
class ScorerReplayRequest:
    """Verifier-owned replay input assembled from authenticated evidence."""

    binding: ScorerExtensionBinding
    task: str
    input_kinds: tuple[str, ...]
    output_kind: str
    schedule_sha256: str
    records: tuple[AuthenticatedScorerRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ScorerExtensionBinding):
            raise ScorerExtensionError("binding must be a ScorerExtensionBinding")
        _require_name(self.task, field_name="task")
        _require_name_tuple(
            self.input_kinds, field_name="input_kinds", allowed=_INPUT_KINDS
        )
        _require_name(self.output_kind, field_name="output_kind")
        _require_sha256(self.schedule_sha256, field_name="schedule_sha256")
        if not isinstance(self.records, tuple) or not self.records:
            raise ScorerExtensionError("records must be a non-empty tuple")
        if not all(
            isinstance(record, AuthenticatedScorerRecord) for record in self.records
        ):
            raise ScorerExtensionError(
                "records must contain AuthenticatedScorerRecord values"
            )
        record_ids = [record.record_id for record in self.records]
        if len(record_ids) != len(set(record_ids)):
            raise ScorerExtensionError("records must not contain duplicate record IDs")

    @property
    def source_records_sha256(self) -> str:
        return _sha256(
            _canonical_json_bytes(
                [_source_record_payload(record) for record in self.records]
            )
        )


@dataclass(frozen=True)
class ScorerRecordResult:
    """One replayed numeric value bound to its authenticated record."""

    record_id: str
    input_sha256: str
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ScorerExtensionError("record result ID must be non-empty")
        _require_sha256(self.input_sha256, field_name="record result input_sha256")
        object.__setattr__(
            self,
            "value",
            _unit_interval_score(self.value, field_name="record result value"),
        )


def _record_result_payload(result: ScorerRecordResult) -> dict[str, object]:
    return {
        "input_sha256": result.input_sha256,
        "record_id": result.record_id,
        "value": result.value,
    }


def scorer_record_results_sha256(results: Sequence[ScorerRecordResult]) -> str:
    if not results:
        raise ScorerExtensionError("record results must not be empty")
    return _sha256(
        _canonical_json_bytes([_record_result_payload(result) for result in results])
    )


@dataclass(frozen=True)
class ScorerExtensionResult:
    """Deterministic verifier replay result from one extension scorer."""

    scorer_id: str
    scorer_version: str
    descriptor_sha256: str
    configuration_sha256: str
    schedule_sha256: str
    source_records_sha256: str
    record_results: tuple[ScorerRecordResult, ...]
    aggregate: float
    aggregate_source_sha256: str
    format_version: str = field(default=SCORER_EXTENSION_RESULT_FORMAT, init=False)
    scorer_abi: str = field(default=SCORER_EXTENSION_ABI_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_scorer_id(self.scorer_id, field_name="scorer_id")
        _require_version(self.scorer_version, field_name="scorer_version")
        _require_sha256(self.descriptor_sha256, field_name="descriptor_sha256")
        _require_sha256(self.configuration_sha256, field_name="configuration_sha256")
        _require_sha256(self.schedule_sha256, field_name="schedule_sha256")
        _require_sha256(self.source_records_sha256, field_name="source_records_sha256")
        if not isinstance(self.record_results, tuple) or not self.record_results:
            raise ScorerExtensionError("record_results must be a non-empty tuple")
        if not all(
            isinstance(result, ScorerRecordResult) for result in self.record_results
        ):
            raise ScorerExtensionError(
                "record_results must contain ScorerRecordResult values"
            )
        record_ids = [result.record_id for result in self.record_results]
        if len(record_ids) != len(set(record_ids)):
            raise ScorerExtensionError(
                "record_results must not contain duplicate record IDs"
            )
        object.__setattr__(
            self,
            "aggregate",
            _unit_interval_score(self.aggregate, field_name="aggregate"),
        )
        expected_aggregate = math.fsum(
            result.value for result in self.record_results
        ) / len(self.record_results)
        if self.aggregate != expected_aggregate:
            raise ScorerExtensionError(
                "aggregate must equal the core arithmetic mean of record results"
            )
        _require_sha256(
            self.aggregate_source_sha256, field_name="aggregate_source_sha256"
        )
        if self.aggregate_source_sha256 != scorer_record_results_sha256(
            self.record_results
        ):
            raise ScorerExtensionError(
                "aggregate_source_sha256 does not match record_results"
            )


def build_scorer_result(
    request: ScorerReplayRequest,
    values: Sequence[int | float],
) -> ScorerExtensionResult:
    """Bind record values and compute the sole core-owned aggregate."""

    if len(values) != len(request.records):
        raise ScorerExtensionError("one result value is required for every record")
    record_results = tuple(
        ScorerRecordResult(
            record_id=record.record_id,
            input_sha256=record.input_sha256,
            value=_unit_interval_score(value, field_name="record result value"),
        )
        for record, value in zip(request.records, values, strict=True)
    )
    return ScorerExtensionResult(
        scorer_id=request.binding.scorer_id,
        scorer_version=request.binding.scorer_version,
        descriptor_sha256=request.binding.descriptor_sha256,
        configuration_sha256=request.binding.configuration_sha256,
        schedule_sha256=request.schedule_sha256,
        source_records_sha256=request.source_records_sha256,
        record_results=record_results,
        aggregate=math.fsum(result.value for result in record_results)
        / len(record_results),
        aggregate_source_sha256=scorer_record_results_sha256(record_results),
    )


def scorer_result_payload(result: ScorerExtensionResult) -> dict[str, object]:
    if not isinstance(result, ScorerExtensionResult):
        raise ScorerExtensionError("result must be a ScorerExtensionResult")
    return {
        "aggregate": result.aggregate,
        "aggregate_source_sha256": result.aggregate_source_sha256,
        "configuration_sha256": result.configuration_sha256,
        "descriptor_sha256": result.descriptor_sha256,
        "format_version": result.format_version,
        "record_results": [
            _record_result_payload(record_result)
            for record_result in result.record_results
        ],
        "schedule_sha256": result.schedule_sha256,
        "scorer_abi": result.scorer_abi,
        "scorer_id": result.scorer_id,
        "scorer_version": result.scorer_version,
        "source_records_sha256": result.source_records_sha256,
    }


def canonical_scorer_result_json(result: ScorerExtensionResult) -> bytes:
    return _canonical_json_bytes(scorer_result_payload(result))


class VerifierReplayScorer(Protocol):
    """Pure scorer implemented by one authorized optional package."""

    abi_version: str

    def descriptor(self) -> ScorerExtensionDescriptor: ...

    def configuration_schema(self) -> Mapping[str, object]: ...

    def replay(self, request: ScorerReplayRequest) -> ScorerExtensionResult: ...

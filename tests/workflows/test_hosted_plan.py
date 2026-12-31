"""Hosted collection is an explicit side-only contract, including on replay."""

from pathlib import Path

import pytest

from examples.workflow_review.generate import generate
from invarlock.core.runtime_provider.offline_profile import PlanValidator, decode
from invarlock.workflows import contracts
from invarlock.workflows.contracts import (
    Doc,
    digest,
    encode,
    expectations,
    read,
    validate,
)
from tests.workflows.test_continuous import use_simulated_engine


def _settings(service: str = "openai") -> Doc:
    routed = service == "openrouter"
    return {
        "profile": "chat-completions-v1",
        "service": service,
        "request_model": "example/chat" if routed else "example-chat",
        "response_model": "example/chat-1" if routed else "example-chat-1",
        "route": "example/region" if routed else None,
        "response_provider": "Example Provider" if routed else None,
        "reasoning": None,
        "input_overhead": 32,
        "max_request_bytes": 32768,
        "max_response_bytes": 65536,
        "timeout_seconds": 30,
    }


def _hosted(model: Doc, service: str = "openai") -> None:
    settings = _settings(service)
    model.update(
        provider="hosted_chat", settings=settings, artifact=digest(settings), seed=0
    )


def _plan(root: Path, workflow: str = "actions") -> Doc:
    path, _, _ = generate(root, selection=[workflow], compact=True)
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop")
    return plan


@pytest.fixture(scope="module", params=["contracts", "src/invarlock/_data/contracts"])
def schema(request):
    root = Path(__file__).resolve().parents[2]
    return PlanValidator(read(root / request.param / "workflow_plan.schema.json"))


def _validate(plan: Doc) -> None:
    validate(plan, expectations(plan, digest("collector")))


def test_local_settings_cannot_cross_providers(tmp_path, schema):
    plan = _plan(tmp_path)
    model = plan["subject"]
    use_simulated_engine(model)
    assert schema.is_valid(plan)
    _validate(plan)
    model["provider"] = "synthetic"
    assert not schema.is_valid(plan)
    with pytest.raises(ValueError):
        _validate(plan)
    model.update(provider="vllm_offline", settings=None)
    assert not schema.is_valid(plan)
    with pytest.raises(ValueError):
        _validate(plan)


@pytest.mark.parametrize("side", ["baseline", "subject"])
def test_explicit_side_with_separate_judge(tmp_path, schema, side):
    plan = _plan(tmp_path, "writing")
    use_simulated_engine(plan["judge"])
    _hosted(plan[side])
    assert schema.is_valid(plan)
    _validate(plan)
    _hosted(plan["baseline" if side == "subject" else "subject"], "openrouter")
    assert schema.is_valid(plan)
    _validate(plan)
    _hosted(plan["judge"])
    assert not schema.is_valid(plan)
    with pytest.raises(ValueError):
        _validate(plan)


@pytest.mark.parametrize("side", ["baseline", "subject"])
def test_hosted_side_requires_compact_single_attempt_plan(tmp_path, schema, side):
    plan = _plan(tmp_path)
    _hosted(plan[side])
    _validate(plan)
    for change in (
        {"format": "invarlock/workflow-plan-v1"},
        {"limits": dict(plan["limits"], attempts=2)},
        {"limits": dict(plan["limits"], unresolved="retry_interrupted")},
    ):
        invalid = {**plan, **change}
        assert not schema.is_valid(invalid)
        with pytest.raises(ValueError):
            _validate(invalid)
    del plan["checkpoint_encoding"]
    assert not schema.is_valid(plan)
    with pytest.raises(ValueError):
        _validate(plan)


def test_hosted_settings_unavailable_to_offline_consumers(tmp_path, schema):
    plan = _plan(tmp_path)
    model = plan["subject"]
    use_simulated_engine(model)
    del model["settings"]["scheduler"]

    def native():
        return decode(
            {
                "profile": encode(model).decode(),
                "context_length": model["context"],
                "batch_size": model["batch_size"],
                "max_output_tokens": model["output"],
                "seed": model["seed"],
                "timeout_seconds": 60,
            }
        )

    assert native() == model
    offline = model.copy()
    _hosted(model)
    with pytest.raises(ValueError, match="invalid vLLM profile"):
        native()
    for bad in (
        dict(model, provider="vllm_offline"),
        dict(model, provider="synthetic"),
        dict(model, settings=None),
        dict(model, settings=offline["settings"]),
        dict(model, batch_size=17),
        dict(model, batch_size=65),
        dict(model, seed=1),
        dict(model, seed=False),
        dict(model, seed=0.0),
        dict(model, endpoint="custom"),
    ):
        invalid = dict(plan, subject=bad)
        assert not schema.is_valid(invalid)
        with pytest.raises(ValueError):
            contracts.validate_hosted_model(bad)
        with pytest.raises(ValueError):
            _validate(invalid)


@pytest.mark.parametrize("service", ["openai", "openrouter"])
def test_hosted_service_settings_closed_and_bounded(tmp_path, schema, service):
    plan = _plan(tmp_path)
    model = plan["baseline"]
    _hosted(model, service)
    settings = model["settings"]

    def reject(bad):
        candidate = dict(model, settings=bad, artifact=digest(bad))
        invalid = dict(plan, baseline=candidate)
        assert not schema.is_valid(invalid)
        with pytest.raises(ValueError):
            _validate(invalid)
        with pytest.raises(ValueError):
            contracts.validate_hosted_model(candidate)

    for key in settings:
        reject({k: v for k, v in settings.items() if k != key})
    invalid_fields: dict[str, list[object]] = {
        "profile": ["chat-completions-v2"],
        "service": ["proxy", "https://example.invalid"],
        "reasoning": ["", True, "auto"],
        "url": ["https://example.invalid"],
        "credential": [None],
        "scheduler": ["continuous-v1"],
        "input_overhead": [0, 65537, True, 1.0],
        "max_request_bytes": [1023, 1048577, 1024.0],
        "max_response_bytes": [1023, 4194305, 1024.0],
        "timeout_seconds": [0, 601, True, 1.0],
    }
    for field, values in invalid_fields.items():
        for value in values:
            reject(dict(settings, **{field: value}))
    for field in ("request_model", "response_model"):
        for value in (
            None,
            "",
            "a\n",
            "a b",
            ".name",
            "a" * 129,
            "https://example.invalid",
            "openrouter/auto",
            "openrouter/free",
            "OpenRouter/Auto",
            "auto",
            "example/chat:free",
            "example/chat:nitro",
            "example/chat:fallback",
        ):
            reject(dict(settings, **{field: value}))
    if service == "openrouter":
        for field in ("route", "response_provider"):
            for value in (None, "", "x\n", "x" * 129, "a@b", "auto://example.invalid"):
                reject(dict(settings, **{field: value}))
        reject(dict(settings, request_model="example/chat:variant"))
        reject(dict(settings, route="auto"))
        reject(dict(settings, route="example provider"))
        reject(dict(settings, response_provider=" Provider"))
    else:
        reject(dict(settings, route="example"))
        reject(dict(settings, response_provider="Example"))


@pytest.mark.parametrize("service", ["openai", "openrouter"])
def test_hosted_service_bounds_and_settings_commitment(tmp_path, schema, service):
    plan = _plan(tmp_path)
    model = plan["subject"]
    _hosted(model, service)
    settings = model["settings"]
    trust = expectations(plan, digest("collector"))
    for reasoning in (None, "none", "low", "medium", "high"):
        model["batch_size"] = 1 if reasoning else 16
        settings.update(
            reasoning=reasoning,
            request_model="example/chat-1" if service == "openrouter" else "ft:chat:1",
            response_model="a" * 128,
            input_overhead=1 if reasoning else 65536,
            max_request_bytes=1024 if reasoning else 1048576,
            max_response_bytes=1024 if reasoning else 4194304,
            timeout_seconds=1 if reasoning else 600,
        )
        assert schema.is_valid(plan)
        with pytest.raises(ValueError, match="digest"):
            _validate(plan)
        model["artifact"] = digest(settings)
        contracts.validate_hosted_model(model)
        _validate(plan)
        with pytest.raises(ValueError, match="inventory mismatch"):
            validate(plan, trust)
    for change in (
        {"output": model["context"]},
        {"batch_tokens": model["context"] - 1},
    ):
        with pytest.raises(ValueError, match="admission budget"):
            contracts.validate_hosted_model({**model, **change})
        with pytest.raises(ValueError, match="admission budget"):
            _validate(dict(plan, subject={**model, **change}))
    model["output"] = plan["limits"]["generated"] + 1
    with pytest.raises(ValueError, match="session limit"):
        _validate(plan)

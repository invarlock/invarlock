"""Offline sizing for one authorized pass over a hosted workflow deployment."""

import json
import socket
from contextlib import nullcontext

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import (
    expectations,
    hosted_transport,
    hosted_wire,
    preflight,
    schedule,
)
from invarlock.workflows.contracts import cases, digest, encode, read
from invarlock.workflows.providers import DockerWorker
from invarlock.workflows.sessions import opening


@pytest.fixture(autouse=True)
def _offline_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("hosted preflight attempted network access or a local worker")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(hosted_transport, "check_access", forbidden)
    monkeypatch.setattr(hosted_transport, "post", forbidden)
    monkeypatch.setattr(DockerWorker, "__init__", forbidden)


def _service(model, *, overhead=37, routed=False):
    settings = {
        "profile": "chat-completions-v1",
        "service": "openrouter" if routed else "openai",
        "request_model": "lab/model" if routed else "example-model",
        "response_model": "lab/model" if routed else "example-model",
        "route": "lab" if routed else None,
        "response_provider": "Lab" if routed else None,
        "reasoning": None,
        "input_overhead": overhead,
        "max_request_bytes": 4096,
        "max_response_bytes": 8192,
        "timeout_seconds": 20,
    }
    model.update(
        provider="hosted_chat",
        settings=settings,
        artifact=digest(settings),
        seed=0,
        context=8192,
        output=128,
        batch_tokens=65536,
    )


def _plan(tmp_path, **options):
    path, trust, _ = generate(tmp_path, compact=True, **options)
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop")
    for _, _, _, variant in cases(plan):
        variant["prompt"] = 'Check "café" and 雪.\n'
    _service(plan["subject"])
    return path, trust, plan


def _save(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def _body_sizes(plan, side):
    return [
        len(hosted_wire.request(plan[side], opening(plan["template"], v)))
        for _, _, _, v in cases(plan)
    ]


@pytest.mark.parametrize("bad", [0, 4097])
def test_hosted_rejects_impossible_request_size(tmp_path, monkeypatch, bad):
    path, trust, plan = _plan(tmp_path, selection=["analysis"], variants=1)
    _service(plan["baseline"])
    _save(path, trust, plan)
    wire_size = bad

    class Counter:
        def call(self, sessions, op):
            assert op == "count"
            return [
                {"input_tokens": wire_size + 37, "rendered": digest("request")}
                for _ in sessions
            ]

    monkeypatch.setattr(schedule, "worker", lambda *a, **kw: nullcontext(Counter()))

    # Isolate returned count validation from the provider's own wire limit.
    with pytest.raises(ValueError, match="request size"):
        preflight(path, trust)
    wire_size = 4096
    assert (
        preflight(path, trust)["deployments"]["subject"]["opening_request_bytes"]
        == 4096
    )


@pytest.mark.parametrize("calls", [0, 3, 63])
def test_service_call_cap_counts_each_variant_once(tmp_path, calls):
    _, _, plan = _plan(tmp_path, selection=["analysis", "actions"], variants=3)
    plan["limits"].update(turns=calls + 1, calls=calls)
    assert schedule.max_service_calls(plan) == 3 + 3 * (1 + calls)


def test_preflight_mixed_deployments_is_offline(tmp_path):
    path, trust, plan = _plan(tmp_path, selection=["analysis", "actions"])
    _save(path, trust, plan)
    (tmp_path / "subject.json").unlink()
    weights = tmp_path / "subject"
    weights.mkdir()
    (weights / "unused.safetensors").write_bytes(b"unused")

    sizes = _body_sizes(plan, "subject")
    status = preflight(path, trust)
    local, service = (status["deployments"][s] for s in ("baseline", "subject"))
    assert local["synthetic"] and "opening_request_bytes" not in local
    assert service["provider"] == "hosted_chat" and not service["synthetic"]
    assert service["input_count_method"] == "request_bytes_plus_overhead"
    assert service["materialized_weight_bytes"] is None
    assert service["opening_request_bytes"] == sum(sizes)
    assert service["largest_request_bytes"] == max(sizes)
    assert service["max_request_bytes"] == 4096
    assert service["max_response_bytes"] == 8192
    assert service["input_overhead"] == 37
    assert service["input_tokens"] == sum(sizes) + 4 * 37
    assert service["largest"] == max(sizes) + 37
    assert service["median_tokens"] == sorted(sizes)[1] + 37
    assert service["p95_tokens"] == max(sizes) + 37
    assert service["max_calls"] == 2 + 2 * 6
    assert service["max_generated_tokens"] == 14 * 128
    assert service["max_opening_concurrency"] == 4
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--preflight",
            "--parallel-preflight",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == status
    assert not (tmp_path / "journal").exists()


def test_opening_byte_cap_includes_exact_encoded_body(tmp_path):
    path, trust, plan = _plan(tmp_path, selection=["analysis"], variants=1)
    model = plan["subject"]
    model["settings"]["max_request_bytes"] = 1024
    model["artifact"] = digest(model["settings"])
    variant = next(cases(plan))[-1]
    variant["prompt"] += "a" * (1024 - _body_sizes(plan, "subject")[0])
    _save(path, trust, plan)
    service = preflight(path, trust)["deployments"]["subject"]
    assert service["opening_request_bytes"] == 1024
    variant["prompt"] += "a"
    _save(path, trust, plan)
    with pytest.raises(ValueError, match="request exceeds byte limit"):
        preflight(path, trust)


def test_wide_hosted_sides_reserve_each_opening_independently(tmp_path):
    path, trust, plan = _plan(
        tmp_path, selection=["analysis"], scenarios=17, variants=1, batch_size=16
    )
    _service(plan["baseline"], overhead=93, routed=True)
    for side, cap in (("baseline", 16), ("subject", 3)):
        model = plan[side]
        size = _body_sizes(plan, side)[0]
        unit = size + model["settings"]["input_overhead"] + model["output"]
        model.update(context=unit, batch_tokens=(cap + 1) * unit - 1)
    _save(path, trust, plan)
    deployments = preflight(path, trust, parallel=True)["deployments"]
    for side, cap in (("baseline", 16), ("subject", 3)):
        stats = deployments[side]
        assert stats["context"] == plan[side]["context"]
        assert stats["context_headroom"] == 0
        assert stats["concurrency"] == 16
        assert stats["max_opening_concurrency"] == cap
        assert stats["max_calls"] == 17
        assert stats["opening_request_bytes"] == sum(_body_sizes(plan, side))

    plan["subject"]["context"] -= 1
    _save(path, trust, plan)
    with pytest.raises(ValueError, match="opening exceeds context"):
        preflight(path, trust)


def test_shortest_openings_cannot_be_combined_across_pages(tmp_path):
    path, trust, plan = _plan(
        tmp_path, selection=["analysis"], scenarios=2, variants=2, batch_size=2
    )
    for index, (_, _, _, variant) in enumerate(cases(plan)):
        if index % 2:
            variant["prompt"] += "z" * 1024
    sizes = _body_sizes(plan, "subject")
    reserved = plan["subject"]["output"] + 37
    context = max(sizes) + reserved
    assert 2 * (min(sizes) + reserved) < context
    plan["subject"].update(context=context, batch_tokens=context)
    _save(path, trust, plan)
    service = preflight(path, trust)["deployments"]["subject"]
    assert service["max_opening_concurrency"] == 1

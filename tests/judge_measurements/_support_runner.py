"""Inspect runner inputs, events and failure cases."""

from __future__ import annotations

import copy
import importlib.metadata
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from invarlock.judge_measurements import CollectionOptions, import_export
from invarlock.judge_measurements.contracts import canonical_payload

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def data():
    plan, exported, frozen = [
        json.loads((FIXTURES / f"{name}.json").read_text())
        for name in ("plan", "export", "frozen")
    ]
    return (
        plan,
        exported,
        frozen,
        CollectionOptions.from_mapping(exported["collection"]),
    )


def frozen_runs(data):
    runs = {
        f"{side}_run": json.loads((FIXTURES / f"{side}_run.json").read_text())
        for side in ("baseline", "subject")
    }
    for side in ("baseline", "subject"):
        for record in runs[f"{side}_run"]["records"]:
            record["input"] = data[2][record["id"]]["input"]
            record["output"] = data[2][record["id"]][side]
    return runs


def ingest(data, exported=None):
    plan, original, frozen, options = data
    return import_export(
        canonical_payload(original if exported is None else exported),
        plan=plan,
        options=options,
        **frozen_runs(data),
    )


def _failure(event, status):
    event["error"] = {
        "status": status,
        "code": "connection",
        "message": "No confirmed response.",
    }
    event["call"]["response"] = None
    event["call"]["error"] = True
    event["output"].update(model=None, request_id=None, finish_reason=None, usage=None)


class Config(SimpleNamespace):
    def model_dump(self, *, exclude_none=False):
        return {
            key: value
            for key, value in vars(self).items()
            if not exclude_none or value is not None
        }


@pytest.fixture
def inputs():
    documents = {
        name: json.loads((FIXTURES / f"{name}.json").read_text())
        for name in ("plan", "export", "baseline_run", "subject_run")
    }
    documents["options"] = CollectionOptions.from_mapping(
        documents["export"]["collection"]
    )
    return documents


@pytest.fixture
def sdk_event(inputs):
    event = copy.deepcopy(inputs["export"]["samples"][0]["events"][0])
    output = event.pop("output")
    return SimpleNamespace(
        **{
            **event,
            "input": [SimpleNamespace(**message) for message in event["input"]],
            "config": Config(**event["config"]),
            "call": SimpleNamespace(**event["call"]),
        },
        output=SimpleNamespace(
            model=output["model"],
            completion=output["completion"],
            metadata={"request_id": output["request_id"]},
            error=None,
            choices=[SimpleNamespace(stop_reason=output["finish_reason"])],
            usage=SimpleNamespace(**output["usage"]),
        ),
    )


def _set_attribute(value, path, replacement):
    for key in path[:-1]:
        value = value[key] if isinstance(key, int) else getattr(value, key)
    key = path[-1]
    if isinstance(key, int):
        value[key] = replacement
    else:
        setattr(value, key, replacement)


def install_inspect_model(monkeypatch):
    """Give one test a fake Inspect SDK with its own event sink and model type."""
    current_sink = None

    @contextmanager
    def use_model_event_sink(sink):
        nonlocal current_sink
        prior = current_sink
        current_sink = sink
        try:
            yield
        finally:
            current_sink = prior

    class Message:
        role = "user"

        def __init__(self, content):
            self.content = content

    class SystemMessage(Message):
        role = "system"

    class AssistantMessage(Message):
        role = "assistant"

    fake_module = SimpleNamespace(
        ChatMessageSystem=SystemMessage,
        ChatMessageUser=Message,
        ChatMessageAssistant=AssistantMessage,
        GenerateConfig=lambda **kwargs: Config(**kwargs),
        use_model_event_sink=use_model_event_sink,
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.263")
    monkeypatch.setitem(sys.modules, "inspect_ai.model", fake_module)
    monkeypatch.setitem(sys.modules, "inspect_ai.model._model", fake_module)

    class Model:
        name = "example-judge"
        calls = 0

        def __init__(self):
            self.config = Config()
            self.api = SimpleNamespace(
                client=SimpleNamespace(max_retries=0),
                config=Config(),
                model_args={},
                responses_api=False,
            )

        def __str__(self):
            return self.name

        @property
        def current_sink(self):
            return current_sink

        def event(self, input, tools, tool_choice, config):
            output = SimpleNamespace(
                model="example-judge-001",
                completion='{"rating":"correct"}',
                error=None,
                metadata=None,
                choices=[SimpleNamespace(stop_reason="stop")],
                usage=SimpleNamespace(
                    input_tokens=30,
                    input_tokens_cache_read=None,
                    input_tokens_cache_write=None,
                    output_tokens=5,
                    total_cost=0.00005,
                ),
            )
            event = SimpleNamespace(
                uuid=f"event-live-{self.calls}",
                model=self.name,
                input=input,
                tools=tools,
                tool_choice=tool_choice,
                config=config,
                retries=0,
                cache=None,
                call=SimpleNamespace(
                    request={
                        "model": self.name,
                        "messages": [
                            {"role": message.role, "content": message.content}
                            for message in input
                        ],
                        "temperature": config.temperature,
                        "top_p": config.top_p,
                        "max_tokens": config.max_tokens,
                        "seed": config.seed,
                        "reasoning_effort": config.reasoning_effort,
                    },
                    response={"rating": "correct"},
                    error=None,
                ),
                output=output,
                error=None,
            )
            return output, event

        async def generate(self, *, input, tools, tool_choice, config, cache):
            self.calls += 1
            output, event = self.event(input, tools, tool_choice, config)
            assert current_sink is not None
            current_sink.on_pending(event)
            current_sink.on_complete(event)
            return output

    return Model

"""Inspect runner inputs, events and failure cases."""

from __future__ import annotations

import copy
import json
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

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example() -> Any:
    return _load(
        "tensorrt_integration_example",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/run.py",
    )


@pytest.fixture(scope="module")
def showcase() -> Any:
    return _load(
        "tensorrt_integration_showcase",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/showcase.py",
    )

from __future__ import annotations

import argparse
import errno
import os
import sys
from pathlib import Path

import pytest

from tests._support_scripts import load_script

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/evaluator-qualification"


@pytest.fixture(
    params=[
        ("inspect", None, "0.3.254"),
        ("batch", "evidently", "0.7.21"),
        ("scalar", "lm-evaluation-harness", "0.4.12"),
    ],
    ids=lambda case: case[0],
)
def qualification(request, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import runner_support

    kind, provider, version = request.param
    module = load_script(
        f"qualification_publication_{kind}",
        EXAMPLE / "maintained" / f"qualify_{kind}.py",
    )
    monkeypatch.setattr(runner_support.importlib.metadata, "version", lambda _: version)
    output = tmp_path / "qualified"
    arguments = {
        "cases": EXAMPLE / "cases.json",
        "schedule": EXAMPLE / "schedule.json",
        "output": output,
    }
    if provider is not None:
        arguments["provider"] = provider

    def install_capture(*, race=False):
        def run(command, **kwargs):
            assert kwargs["env"]["PYTHONPATH"] == str(EXAMPLE)
            assert kwargs["env"]["UV_PYTHON"] == sys.executable
            assert kwargs["env"]["UV_ISOLATED"] == "1"
            args = argparse.Namespace(
                **{
                    name.replace("-", "_"): Path(
                        command[command.index("--" + name) + 1]
                    )
                    for name in (
                        "profile",
                        "schedule",
                        "cases",
                        "dependency-lock",
                        "raw-output",
                        "export",
                    )
                }
            )
            runner_support.finish_deterministic(
                args=args,
                entrypoint="publication test",
                scores=[1.0, 0.0],
                details=[{}, {}],
                environment=[],
            )
            if race:
                output.mkdir()

        monkeypatch.setattr(module.subprocess, "run", run)

    return module, arguments, install_capture


def test_current_qualification_does_not_replace_racing_empty_directory(qualification):
    module, arguments, install_capture = qualification
    install_capture(race=True)
    with pytest.raises(OSError) as error:
        module.execute(**arguments)
    assert error.value.errno == errno.EEXIST
    output = arguments["output"]
    assert output.is_dir() and list(output.iterdir()) == []
    assert list(output.parent.iterdir()) == [output]


def test_current_qualification_pins_the_invoking_python(qualification, monkeypatch):
    monkeypatch.setenv("UV_ISOLATED", "0")
    module, arguments, install_capture = qualification
    install_capture()
    assert module.execute(**arguments)["scores"] == [1.0, 0.0]
    assert os.environ["UV_ISOLATED"] == "0"

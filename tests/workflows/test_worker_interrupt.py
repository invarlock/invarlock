"""An interrupt during drain must propagate after scoped worker cleanup."""

import subprocess
from unittest.mock import Mock

import pytest

from invarlock.workflows.providers import DockerWorker


@pytest.mark.parametrize("phase", ["stdin", "wait", "exited"])
def test_interrupt_during_drain(monkeypatch, phase):
    engine = object.__new__(DockerWorker)
    engine.name = "generation-fixture"
    process = engine.process = Mock()
    interrupt = KeyboardInterrupt()
    process.poll.return_value = 0 if phase == "exited" else None
    if phase == "stdin":
        process.stdin.close.side_effect = interrupt
    else:
        process.wait.side_effect = [interrupt, 0]
    remove = Mock()
    monkeypatch.setattr(subprocess, "run", remove)

    with pytest.raises(KeyboardInterrupt) as error:
        engine.close(force=False)
    assert error.value is interrupt
    process.stdout.close.assert_called_once_with()
    if phase == "exited":
        remove.assert_not_called()
        process.kill.assert_not_called()
        return
    remove.assert_called_once_with(
        ["docker", "rm", "-f", engine.name],
        capture_output=True,
        timeout=20,
        check=False,
    )
    process.kill.assert_called_once_with()
    process.wait.assert_called_with()

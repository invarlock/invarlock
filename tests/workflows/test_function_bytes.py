"""A function observation must cover the complete starting source."""

import json
from unittest.mock import patch

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import contracts, preflight, software
from invarlock.workflows.contracts import digest, encode, read


def source(size):
    head = "def solve(x): return x + 1\n# 単位 "
    return head + "x" * (size - len(head.encode()))


def test_actual_function_dispatch_checks_utf8_bytes():
    with patch.object(software, "_isolated", return_value=("observed", b"1")) as send:
        image = digest("fixture")
        data = source(65536)
        assert software._run(image, "python", data, 0)["value"] == 1
        send.assert_called_once_with(image, "python", data.encode(), x=0)
        send.reset_mock()
        with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
            software._run(image, "python", source(65537), 0)
        send.assert_not_called()


@pytest.mark.parametrize("task", ["identification", "repair"])
def test_function_byte_limit_before_worker_admission(task, tmp_path):
    path, trust, _ = generate(
        tmp_path, selection=[task], variants=1, function_image=digest("fixture")
    )
    plan, signer = read(path), read(trust)["signer"]
    rule = next(contracts.cases(plan))[-1]["grade"]
    rule["starting"] = source(65536)
    contracts.validate(plan, contracts.expectations(plan, signer))
    with patch.object(software, "_run", side_effect=AssertionError("launched worker")):
        for size in (65537, 65538):
            rule["starting"] = source(size)
            path.write_bytes(encode(plan))
            approved = contracts.expectations(plan, signer)
            trust.write_bytes(encode(approved))
            with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
                preflight(path, trust)
            with pytest.raises(ValueError, match="65536 UTF-8 bytes"):
                software.preflight(plan, tmp_path)
            # Historical function images read the extra byte without rejecting it.
            if size == 65537:
                contracts._validated_size(plan, approved, exported=path)
                contracts._validated_size(plan, approved, rescore=True)
            else:
                with pytest.raises(ValueError, match="65537 UTF-8 bytes"):
                    contracts._validated_size(plan, approved, exported=path)
                with pytest.raises(ValueError, match="65537 UTF-8 bytes"):
                    contracts._validated_size(plan, approved, rescore=True)
            scripted = {**plan, "runner": "synthetic"}
            contracts.validate(scripted, contracts.expectations(scripted, signer))


def test_replay_can_only_bind_bytes_the_worker_could_read():
    answer = json.dumps({"source": None, "reason": "Adds one at zero."})
    image = digest("historical fixture")
    for size in (65536, 65537, 65538):
        data = source(size)
        rule = {
            "kind": "repair",
            "language": "python",
            "starting": data,
            "faulty": False,
            "tests": [[0, 1]],
        }
        fixture = {digest(["python", data]): {"0": 1}}
        record = software.observe(rule, answer, "synthetic", fixture)
        assert software.replay(rule, answer, "synthetic", record) == (1, "passed")
        recorded = {**record, "runner": image}
        if size <= 65537:
            assert software.replay(rule, answer, image, recorded) == (1, "passed")
        else:
            with pytest.raises(ValueError, match="65537 UTF-8 bytes"):
                software.replay(rule, answer, image, recorded)

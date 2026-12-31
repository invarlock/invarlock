"""Execute one protected vector with the same isolated multi-file worker."""

import json
import os

import pytest

from examples.workflow_review.projects.fixture import example
from invarlock import workflows
from invarlock.workflows import protected, software
from invarlock.workflows.contracts import digest, encode


def prepare(tmp_path, language, task, image):
    rule, answer, asset, _ = example(language, task, True)
    probes = list(range(24336))
    asset["tests"] = [{"input": i, "expected": i + 2} for i in probes]
    path = tmp_path / "fixture.json"
    path.write_bytes(encode(asset))
    suite = {k: v for k, v in rule.items() if k not in ("tests", "kind", "asset")}
    driver = next(k for k in asset["files"] if k.startswith("main."))
    suite.update(
        environment=image,
        driver=rule["starting"][driver],
        count=len(probes),
        inputs=digest(probes),
        expected=digest([i + 2 for i in probes]),
    )
    return suite, json.dumps(answer), path


def test_runner_requires_complete_asset_and_separate_fixed_image(tmp_path, monkeypatch):
    image = digest("pinned image")
    suite, answer, path = prepare(tmp_path, "python", "repair", image)
    seen = []

    def execute(identity, language, payload):
        data = json.loads(payload)
        assert image == identity and language == "python"
        assert (
            set(data) == {"files", "inputs"} and len(data["inputs"]) == suite["count"]
        )
        seen.append(data["files"])
        values = [i + 2 for i in data["inputs"]]
        if len(seen) == 1:
            values[0] += 1
        return "observed", encode(values)

    monkeypatch.setattr(software, "_run_project", execute)
    for field in ["environment", "driver", "inputs", "expected", "count", "editable"]:
        value = {"count": 1, "editable": ["main.py", "count.py"]}.get(
            field, digest("wrong")
        )
        with pytest.raises(ValueError):
            workflows.run_project_checks(
                {**suite, field: value}, answer, path, image=image
            )
    with pytest.raises(ValueError):
        workflows.run_project_checks(
            {**suite, "environment": "mutable"}, answer, path, image="mutable"
        )
    assert not seen
    runs = workflows.run_project_checks(suite, answer, path, image=image)
    assert len(seen) == 2 and seen[0] != seen[1]
    assert len(encode(runs)) < 2048
    assert protected.replay(suite, answer, runs) == (1, "review_required")
    data = json.loads(path.read_bytes())
    data["tests"].pop()
    path.write_bytes(encode(data))
    with pytest.raises(ValueError):
        workflows.run_project_checks(suite, answer, path, image=image)
    assert len(seen) == 2


def test_probe_cannot_reuse_a_full_batch_value(tmp_path, monkeypatch):
    image = digest("local")
    suite, answer, path = prepare(tmp_path, "python", "defect", image)
    calls = []

    def execute(identity, language, payload):
        body = json.loads(payload)
        calls.append((body["files"], len(body["inputs"])))
        if len(calls) == 1:
            # A difference exists in the full batch. The isolated probe
            # returns the same value as both references.
            return "observed", encode([3] + [i + 2 for i in range(1, suite["count"])])
        assert body["inputs"] == [0]
        return "observed", encode([2])

    monkeypatch.setattr(software, "_run_project", execute)
    runs = workflows.run_project_checks(suite, answer, path, image=image)
    assert calls[0][0] == calls[3][0] and calls[1][0] != calls[2][0]
    assert [size for _, size in calls] == [24336, 1, 1, 1]
    assert protected.replay(suite, answer, runs) == (0, "missed_defect")


@pytest.mark.manual
@pytest.mark.parametrize("language", ["python", "typescript", "go"])
@pytest.mark.parametrize("task", ["repair", "defect"])
def test_real_ordered_suite(tmp_path, language, task):
    image = os.environ.get("INVARLOCK_PROJECT_IMAGE")
    if not image:
        pytest.skip("requires a locally approved project runner")
    suite, answer, path = prepare(tmp_path, language, task, image)
    runs = workflows.run_project_checks(suite, answer, path, image=image)
    assert [r["count"] for r in runs] == (
        [24336, 24336] if task == "repair" else [24336, 1, 1, 1]
    )
    assert protected.replay(suite, answer, runs) == (1, "review_required")

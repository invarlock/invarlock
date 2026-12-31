"""The project checker can compare probes with protected per-input expectations."""

import json

import pytest

from invarlock.workflows import projects, protected
from invarlock.workflows.contracts import digest, encode


@pytest.mark.parametrize("ref", [1, 2])
@pytest.mark.parametrize("interrupted", [False, True])
def test_known_input_in_private_vector(tmp_path, monkeypatch, ref, interrupted):
    files = {"main.py": "# inert", "count.py": "# starting"}
    refs = [{**files, "count.py": "# " + name} for name in ("a", "b")]
    data = {
        "files": files,
        "references": refs,
        "tests": [{"input": x, "expected": x} for x in (0, 1)],
    }
    path = tmp_path / "asset.json"
    path.write_bytes(encode(data))
    suite = {
        "language": "python",
        "task": "defect",
        "faulty": True,
        "entry": "count.py",
        "entry_lines": 1,
        "editable": ["count.py"],
        "starting": projects.tree(files),
        "driver": digest(files["main.py"]),
        "references": [digest(projects.tree(r)) for r in refs],
        "environment": digest("fixture"),
        "count": 2,
        "inputs": digest([0, 1]),
        "expected": digest([0, 1]),
    }
    ans = json.dumps(
        {
            "finding": "fault",
            "entry": "count.py",
            "line": 1,
            "cause": "Positive counts are reduced by one.",
            "probe": 1,
            "expected": ref,
        }
    )

    def simulated(_executor, _runner, _language, tree, inputs):
        assert tree == files or tree in refs
        if interrupted and tree == files and inputs == [1]:
            return "interrupted", []
        return "observed", [0, 0] if inputs == [0, 1] else [0] if tree == files else [
            ref
        ]

    monkeypatch.setattr(projects, "invoke", simulated)
    if ref == 1:
        runs = protected.run_project_checks(
            suite, ans, path, image=suite["environment"]
        )
        result = (None, "infrastructure") if interrupted else (1, "review_required")
        assert protected.replay(suite, ans, runs) == result
    else:
        with pytest.raises(ValueError, match="probe contradicts"):
            protected.run_project_checks(suite, ans, path, image=suite["environment"])

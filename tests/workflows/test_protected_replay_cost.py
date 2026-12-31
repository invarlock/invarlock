"""Protected project replay still checks the exact answer and ordered test vector."""

from unittest.mock import patch

from invarlock import public_contracts
from invarlock.workflows import contracts, projects, protected
from invarlock.workflows.contracts import digest, encode


def _suite():
    files = {"main.py": "# inert", "part.py": "# starting"}
    refs = [{**files, "part.py": marker} for marker in ("# first", "# second")]
    inputs = [*range(128), {"x": [1]}, {"x": True}, {"x": 1}, {"x": 1}]
    expected = [*range(128), 4, False, 2, 2]
    suite = {
        "task": "defect",
        "language": "python",
        "faulty": True,
        "entry": "part.py",
        "entry_lines": 1,
        "editable": ["part.py"],
        "starting": projects.tree(files),
        "references": [digest(projects.tree(ref)) for ref in refs],
        "environment": digest("fixture"),
        "driver": digest(files["main.py"]),
        "count": len(inputs),
        "inputs": digest(inputs),
        "expected": digest(expected),
    }
    data = {
        "files": files,
        "references": refs,
        "tests": [
            {"input": x, "expected": y} for x, y in zip(inputs, expected, strict=True)
        ],
    }
    answer = encode(
        {
            "finding": "fault",
            "line": 1,
            "entry": "part.py",
            "cause": "Wrong count.",
            "probe": {"x": 1},
            "expected": 2,
        }
    ).decode()
    return suite, data, answer


def test_replay_parses_each_answer_once():
    suite, _, answer = _suite()
    runs = [
        {**job, "status": "observed", "outputs": digest(value)}
        for job, value in zip(
            protected.requests(suite, answer),
            [[0] * suite["count"], [2], [2], [1]],
            strict=True,
        )
    ]
    with patch.object(
        protected, "parse_submission", wraps=projects.parse_submission
    ) as parsed:
        assert protected.replay(suite, answer, runs) == (1, "review_required")
        assert protected.replay(
            suite, answer.replace('"expected":2', '"expected":3'), runs
        ) == (
            0,
            "missed_defect",
        )
    assert parsed.call_count == 2


def test_checks_reuse_only_the_packaged_schema(tmp_path):
    import pytest

    suite, data, answer = _suite()
    path = tmp_path / "inert.json"
    path.write_bytes(encode(data))

    def simulate(_executor, _runner, _language, files, inputs):
        return "observed", [int(files != data["files"]) + 1] * len(inputs)

    def run():
        return protected.run_project_checks(
            suite, answer, path, image=suite["environment"]
        )

    contracts._schema()
    with (
        patch.object(projects, "invoke", simulate),
        patch.object(
            public_contracts,
            "_load_object_contract",
            wraps=public_contracts._load_object_contract,
        ) as load,
        patch.object(protected, "digest", wraps=digest) as hashed,
    ):
        assert protected.replay(suite, answer, run()) == (1, "review_required")
        # The second occurrence of a probe has to agree as well.
        data["tests"][-1]["expected"] = 3
        suite["expected"] = digest([t["expected"] for t in data["tests"]])
        path.write_bytes(encode(data))
        with pytest.raises(ValueError, match="probe contradicts"):
            run()
        suite["count"] = float(suite["count"])
        with pytest.raises(ValueError, match="unapproved"):
            run()
    assert not load.called
    assert not any(
        call.args[0] in ([127], [{"x": [1]}]) for call in hashed.call_args_list
    )


def test_repair_hashes_each_edit_once_during_validation():
    suite, _, _ = _suite()
    suite.update(task="repair", references=[], editable=["part.py", "other.py"])
    suite["starting"]["other.py"] = digest("# other")

    def check(second):
        edits = {"part.py": "# changed", "other.py": second}
        return projects.parse_submission(suite, encode({"edits": edits}).decode())[1]

    with patch.object(projects, "digest", wraps=digest) as hashed:
        assert check("# updated") is None
        assert check("# other") == "invalid_submission"
    assert hashed.call_count == 4

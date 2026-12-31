"""Check complete project requests without launching any worker."""

import json

import pytest

from invarlock.engine import digest, workflows
from invarlock.workflows import projects, protected, software
from invarlock.workflows.contracts import encode
from tests.workflows.test_external_projects import make_case


@pytest.mark.parametrize(
    "change",
    [
        {"count": 0},
        {"count": 1.0},
        {"count": 1048577},
        {"inputs": None},
        {"driver": None},
        {"expected": None},
        {"unknown": True},
    ],
)
def test_request_preview_requires_the_closed_suite(tmp_path, change):
    suite = make_case(tmp_path)["suite"]
    with pytest.raises(ValueError, match="suite"):
        workflows.project_requests(suite | change, "{}")


def test_absent_answer_is_not_an_empty_submission(tmp_path, monkeypatch):
    case = make_case(tmp_path)
    suite, path, image = case["suite"], case["asset_path"], case["environment"]["image"]
    assert [j["role"] for j in workflows.project_requests(suite, "")] == ["before"]
    with pytest.raises(ValueError, match="answer"):
        workflows.project_requests(suite, None)
    case["answer"] = None
    with pytest.raises(ValueError, match="answer"):
        workflows.run_external_project_checks(**case, execute=lambda *_: pytest.fail())
    suite["environment"] = image
    path.write_bytes(encode(json.loads(path.read_bytes()) | {"driver": case["driver"]}))
    monkeypatch.setattr(software, "_run_project", lambda *_: pytest.fail("dispatched"))
    with pytest.raises(ValueError, match="answer"):
        workflows.run_project_checks(suite, None, path, image=image)


@pytest.mark.parametrize("defect", [False, True])
def test_later_job_must_fit_before_first_callback(tmp_path, monkeypatch, defect):
    case = make_case(tmp_path, defect=defect)
    suite = case["suite"]
    item = 'ø"\n' * 64
    submission = json.loads(case["answer"])
    if defect:
        submission["probe"] = item
    else:
        submission["edits"]["count.py"] = item
    answer = case["answer"] = json.dumps(submission)
    sizes = []
    outputs = {
        "before": [2, 3],
        "after": [4, 6],
        "reference": [6],
        "alternate": [6],
        "probe": [3],
    }

    def execute(job, payload):
        sizes.append(len(payload))
        values = outputs[job["role"]]
        return {"request": digest(job), "status": "observed", "outputs": values}

    def run():
        return workflows.run_external_project_checks(**case, execute=execute)

    assert protected.replay(suite, answer, run()) == (1, "review_required")
    limit = max(sizes)
    assert sizes[0] < limit
    monkeypatch.setattr(projects, "ASSET_LIMIT", limit)
    assert protected.replay(suite, answer, run()) == (1, "review_required")
    sizes.clear()
    monkeypatch.setattr(projects, "ASSET_LIMIT", limit - 1)
    with pytest.raises(ValueError, match="input too large"):
        run()
    assert sizes == []

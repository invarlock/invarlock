"""Check operator-facing schedule advice and byte accounting after verification."""

from hashlib import sha256
from pathlib import Path

import pytest

from examples.workflow_review import admission
from invarlock.engine import workflows
from invarlock.workflows.contracts import digest, encode
from tests.workflows.test_qualification_journey import _panel


def test_admission_text_withholds_faster_schedule_with_changed_tokens(
    tmp_path, monkeypatch, capsys
):
    requirements, runs = _panel(tmp_path, monkeypatch, change_tokens=True)
    reviews = workflows.qualify_schedules(requirements, runs)["reviews"]
    samples = [
        admission.Sample(
            reviews[name]["review"],
            "subject",
            "simulated",
            896,
            seconds,
            guard_stopped=False,
        )._asdict()
        for name, seconds in (("serial", 2), ("batch", 1))
    ]
    observations = tmp_path / "observations.json"
    observations.write_bytes(
        encode(
            {
                "before": "serial",
                "candidate": "batch",
                "device": "simulated",
                "role": "subject",
                "minimum_free_bytes": 128,
                "samples": samples,
            }
        )
    )
    args = [
        str(requirements),
        str(observations),
        sha256(observations.read_bytes()).hexdigest(),
    ]
    for name, root in runs.items():
        args.extend(["--workflow-run", f"{name}={root}"])
    assert admission.main(args) == 1
    output = capsys.readouterr().out
    assert "Schedule changed. Candidate peak 2 of 2." in output
    assert "0 lacked a width." in output
    assert "Opening upper bound 2 with 6 sessions" in output
    assert "No recommendation (illustrative inputs, changed outputs)." in output


@pytest.mark.parametrize(
    ("role", "rows", "error"),
    [
        ("baseline", [], "unexpected deployment page"),
        ("subject", [{"id": "other"}], "unexpected deployment record"),
        ("subject", [{"id": "case", "answer": "ok "}], "final answer differs"),
        ("subject", [], "missing deployment records"),
    ],
)
def test_benchmark_rejects_page_drift_when_counting_final_bytes(
    tmp_path, monkeypatch, role, rows, error
):
    monkeypatch.syspath_prepend(str(Path(admission.__file__).parent))
    from examples.workflow_review import benchmark

    page = tmp_path / "page.json"
    subject = {"evidence": [page.name], "answer_sha256": digest("ok")}
    variant = {"id": "case", "subject": subject}
    profile = {"workflows": [{"variants": [variant]}]}
    page.write_bytes(encode({"body": {"role": role, "rows": rows}}))
    with pytest.raises(ValueError, match=error):
        benchmark.final_answer_bytes(tmp_path, profile, "subject")

"""Probe gates on retained indexed tests and protected single-input vectors."""

import json

import pytest

from invarlock.workflows import projects, protected
from invarlock.workflows.contracts import digest


def _check(kind, *, inputs=(1,), probe=1, claim=1, refs=(1, 1), found=0, gap=None):
    answer = json.dumps(
        {
            "finding": "fault",
            "entry": "count.py",
            "line": 1,
            "cause": "Positive counts are reduced by one.",
            "probe": probe,
            "expected": claim,
        }
    )
    rule = {
        "language": "python",
        "task": "defect",
        "faulty": True,
        "entry": "count.py",
        "entry_lines": 1,
        "editable": ["count.py"],
        "starting": {"count.py": digest("start"), "main.py": digest("driver")},
        "references": [digest("a"), digest("b")],
    }
    values = ([0] * len(inputs), [refs[0]], [refs[1]], [found])
    if kind == "protected":
        rule.update(
            count=len(inputs),
            inputs=digest(list(inputs)),
            expected=digest(list(inputs)),
            driver=digest("driver"),
            environment=digest("cpu"),
        )
        runs = [
            {**job, "status": "observed", "outputs": digest(v)}
            for job, v in zip(protected.requests(rule, answer), values, strict=True)
        ]
        if gap:
            runs[gap[0]].update(status=gap[1], outputs=None)
        return protected.replay(rule, answer, runs)
    rule.update(
        kind="project",
        asset=digest("example"),
        tests=[{"input": digest(x), "expected": digest(x)} for x in inputs],
    )
    projects.validate(rule)
    header, jobs, _, _ = projects._jobs(rule, answer, "synthetic")
    runs = [
        {
            "role": role,
            "tree": tree,
            "inputs": digest(xs),
            "status": "observed",
            "outputs": [digest(x) for x in v],
        }
        for (role, tree, xs), v in zip(jobs, values, strict=True)
    ]
    if gap:
        runs[gap[0]].update(status=gap[1], outputs=[])
    return projects.replay(rule, answer, "synthetic", {**header, "runs": runs})


@pytest.mark.parametrize("kind", ["indexed", "protected"])
def test_matching_probe_rejects_contradictory_references(kind):
    with pytest.raises(ValueError, match="probe contradicts"):
        _check(kind, claim=2, refs=(2, 2))


@pytest.mark.parametrize("kind", ["indexed", "protected"])
def test_identical_start_invocation_cannot_change(kind):
    with pytest.raises(ValueError, match="probe contradicts"):
        _check(kind, found=2)


def test_indexed_checks_bind_the_matched_test():
    with pytest.raises(ValueError, match="probe contradicts"):
        _check("indexed", inputs=(0, 1), claim=2, refs=(2, 2))


@pytest.mark.parametrize("kind", ["indexed", "protected"])
def test_consistent_and_unrelated_probes(kind):
    assert _check(kind) == (1, "review_required")
    assert _check(kind, claim=2) == (0, "missed_defect")
    assert _check(kind, refs=(1, 2)) == (None, "unresolved_probe")
    assert _check(kind, probe=2, claim=2, refs=(2, 2), found=1) == (
        1,
        "review_required",
    )
    # A batch value is not a replacement for a separate isolated run.
    assert _check(kind, inputs=(0, 1), found=1) == (0, "missed_defect")


@pytest.mark.parametrize("kind", ["indexed", "protected"])
@pytest.mark.parametrize("status", ["interrupted", "infrastructure", "invalid"])
def test_unavailable_reference_cannot_hide_conflicting_start(kind, status):
    gap = (1, status)
    with pytest.raises(ValueError, match="identical starting invocation"):
        _check(kind, found=2, gap=gap)
    reason = "unresolved_probe" if status == "invalid" else "infrastructure"
    assert _check(kind, gap=gap) == (None, reason)
    # Even conflicting references do not explain two different starting results.
    with pytest.raises(ValueError, match="identical starting invocation"):
        _check(kind, refs=(1, 2), found=2)


@pytest.mark.parametrize("kind", ["indexed", "protected"])
@pytest.mark.parametrize("missing", [0, 3])
def test_unavailable_start_cannot_hide_known_reference_conflict(kind, missing):
    gap = (missing, "interrupted")
    with pytest.raises(ValueError, match="expected project result"):
        _check(kind, refs=(2, 2), gap=gap)
    assert _check(kind, gap=gap) == (None, "infrastructure")
    assert _check(kind, probe=2, refs=(2, 2), gap=gap) == (None, "infrastructure")

"""Repeated judge prompts must keep the same task and checkpoint identities."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import contracts, ratings, schedule


@pytest.mark.parametrize("masked", [True, False])
def test_repeated_prompts_bind_independent_trials(tmp_path, masked):
    path, _, _ = generate(tmp_path, selection=["synthesis"], batch_size=2)
    plan = contracts.read(path)
    rating = plan["workflows"][0]["rating"]
    if masked:
        rating["reviewers"] = [contracts.digest(1), contracts.digest(2)]
    rows = {
        side: {
            slot: {"answer": "A🌐\n" if i == 0 or side == "baseline" else None}
            for i, (slot, *_rest) in enumerate(contracts.cases(plan))
        }
        for side in contracts.SIDES
    }
    jobs = schedule.jobs(plan, "judge", rows)
    binding = schedule.PageDigest()
    pages = schedule.pages(plan, "judge", jobs, binding)
    assert contracts.digest(next(pages)) == binding.finish()
    # A changed lookalike prompt after a yield must bind the edited reference.
    jobs[2]["prompt"]["reference"] += '"ß\t\x00'
    jobs[4]["prompt"]["criteria"] = [{"id": "alpha"}]
    jobs[5]["prompt"]["criteria"] = [{"id": "beta"}]
    for group in pages:
        assert contracts.digest(group) == binding.finish()
    plan_id = contracts.digest(plan)
    tasks = ratings.assignments(plan_id, jobs)
    assert len(tasks) == (2 if masked else 0)
    for reviewer, task in tasks.items():
        expected = {
            contracts.digest([plan_id, job["id"], job["prompt"]]): job["prompt"]
            for job in jobs
            if job["reviewer"] == reviewer and job["prompt"]["answer"] is not None
        }
        assert len(expected) == 3 and task["items"] == expected

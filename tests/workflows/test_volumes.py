"""Partition whole signed pages without changing the unit of analysis."""

import json
import shutil

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows.contracts import encode, read


def repin(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))


def volumes(size=131072):
    return {
        "format": "invarlock/workflow-volumes-v1",
        "volume_bytes": size,
        "max_volumes": 100,
        "total_bytes": 67108864,
    }


def issue(root, split):
    path, trust, key = generate(
        root,
        scenarios=8,
        selection=["writing", "intake"],
        compact=True,
        batch_size=4,
        answer_bytes=4096,
        group=True,
        reject=True,
    )
    plan = read(path)
    if split:
        plan["packaging"] = volumes()
        repin(path, trust, plan)
    journal = root / "journal"
    assert not workflows.storage_requirements(path, trust)["storage_warning"]
    for role in ("baseline", "subject", "checks", "judge"):
        assert workflows.collect(path, trust, key, journal, role)["complete"]
    out = root / "review"
    profile = workflows.publish(path, trust, key, journal, out)
    assert profile == workflows.verify(out, trust)
    return path, trust, out, profile


def test_volume_limits_and_independent_plan(tmp_path):
    path, trust, _ = generate(tmp_path, compact=True, selection=["intake"])
    plan = read(path)
    plan["packaging"] = volumes()
    path.write_bytes(encode(plan))
    with pytest.raises(ValueError):
        workflows.storage_requirements(path, trust)
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["volume_bytes"] == 131072
    for field, v in (
        ("volume_bytes", 402653185),
        ("max_volumes", 0),
        ("enabled", True),
        ("total_bytes", 2147483649),
    ):
        bad = {**plan, "packaging": {**volumes(), field: v}}
        repin(path, trust, bad)
        with pytest.raises(ValueError):
            workflows.storage_requirements(path, trust)


def test_partitioned_review_has_one_decision_and_rejects_lost_pages(tmp_path):
    _, trust, out, many = issue(tmp_path / "parts", True)
    _, _, _, one = issue(tmp_path / "flat", False)
    assert many["policy_result"] == one["policy_result"] == "regression"
    assert len(many["volumes"]) > 1
    for w, ref in zip(many["workflows"], one["workflows"], strict=True):
        for field in (
            "counts",
            "variant_results",
            "independent_units",
            "interval",
            "policy_result",
            "unit_results",
        ):
            assert w[field] == ref[field]
        assert w["independent_units"] == 1
        assert all(
            (out / f).is_file()
            for v in w["variants"]
            for k in ("baseline", "subject")
            for f in v[k]["evidence"]
        )
    parts = sorted(x for x in out.iterdir() if x.is_dir())
    assert len(parts) == len(many["volumes"])
    assert all(sum(t.stat().st_size for t in x.iterdir()) <= 131072 for x in parts)
    a, b = parts[:2]
    holding = tmp_path / "held"
    a.rename(holding)
    with pytest.raises((ValueError, OSError)):
        workflows.verify(out, trust)
    shutil.copytree(b, a)
    with pytest.raises((ValueError, OSError)):
        workflows.verify(out, trust)
    shutil.rmtree(a)
    holding.rename(a)
    (b / "extra.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        workflows.verify(out, trust)
    (b / "extra.json").unlink()
    page = next(b.iterdir())
    saved = page.read_bytes()
    page.write_bytes(next(a.iterdir()).read_bytes())
    with pytest.raises(ValueError):
        workflows.verify(out, trust)
    page.write_bytes(saved)
    assert workflows.verify(out, trust) == many
    assert (
        json.loads((out / "workflow.json").read_bytes())["body"]["format"]
        == "invarlock/workflow-volumes-v1"
    )


def test_signed_review_reserves_the_ballot_and_the_actual_record_format(tmp_path):
    from invarlock.workflows.contracts import digest
    from invarlock.workflows.storage import row_bytes

    path, trust, _ = generate(
        tmp_path, scenarios=10, selection=["writing"], session_bytes=32768, compact=True
    )
    plan = read(path)
    plan["packaging"] = volumes(4 * 1024**2)
    plan["packaging"]["total_bytes"] = 4 * 1024**2
    plan["limits"]["journal_bytes"] = 4 * 1024**2
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"]
    rating = plan["workflows"][0]["rating"]
    rating.update(reviewers=[digest("a"), digest("b")], adjudicator=digest("c"))
    plan["judge"] = None
    repin(path, trust, plan)
    projection = workflows.storage_requirements(path, trust)
    assert projection["storage_warning"] is None
    human = row_bytes(plan, "judge", {"reviewer": digest("a")})
    assert 512 <= human < row_bytes(plan, "judge", {"reviewer": None})
    # Ballots are a single required signed page. A smaller page cannot
    # silently split, omit or sample decisions to stay under the limit.
    plan["limits"]["bytes"] = 8192
    plan["packaging"]["volume_bytes"] = 65536
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"]
    rating.update(repetitions=1, reviewers=[digest("a")], adjudicator=None)
    repin(path, trust, plan)
    assert not workflows.storage_requirements(path, trust)["storage_warning"]

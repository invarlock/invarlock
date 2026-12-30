"""A routing observation is attributable to an exact answer and method."""

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows.contracts import digest, encode, read


def test_routing_requires_exact_observation_and_preserves_unfinished_work(tmp_path):
    path, trust, key = generate(
        tmp_path, compact=True, selection=["intake", "identification"]
    )
    _, pin, assessor = generate(tmp_path / "other", selection=["intake"])
    plan = read(path)
    group = plan["workflows"][0]
    for v in group["scenarios"][0]["variants"]:
        v["grade"] = {
            "kind": "assessment",
            "method": digest("rubric"),
            "material": digest(v["id"]),
            "assessor": read(pin)["signer"],
        }
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    j = tmp_path / "journal"
    for role in ("baseline", "subject"):
        workflows.collect(path, trust, key, j, role)
    requests = workflows.assessment_requests(path, trust, j)
    assert len(requests) == 4
    with pytest.raises((OSError, ValueError)):
        workflows.collect(path, trust, key, j, "checks")
    assert not list(j.glob("checks-*"))
    from typer.testing import CliRunner

    from invarlock.cli.app import app

    target = tmp_path / "requests"
    exported = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--journal",
            str(j),
            "--workflow-stage",
            "assess",
            "--output",
            str(target),
            "--json",
        ],
    )
    assert exported.exit_code == 0, exported.stdout
    assert len(list(target.glob("*.json"))) == 4
    for request in requests:
        data = read(target / (digest(request)[7:] + ".json"))
        assert (
            digest(data["record"]) == request["session"] and data["request"] == request
        )
        case = next(
            v
            for v in group["scenarios"][0]["variants"]
            if v["id"] == request["slot"].split("/")[-1]
        )
        expected = (read(trust)["plan"], request["slot"], request["side"], case)
        assert workflows.verify_assessment_input(data, *expected) == data["record"]
        for bad in (
            {**data, "record": {**data["record"], "answer": "switched"}},
            {**data, "request": {**request, "side": "other"}},
        ):
            with pytest.raises(ValueError, match="assessment input"):
                workflows.verify_assessment_input(bad, *expected)
    with pytest.raises(ValueError):
        workflows.attest(requests[0], key, "passed", {}, tmp_path)
    for item, route in zip(
        requests, ["passed", "manual", "execute", "failed"], strict=True
    ):
        workflows.attest(item, assessor, route, {"control": True}, tmp_path)
    # Ordinary function checks share the same stage but do not request a signature.
    assert workflows.collect(path, trust, key, j, "checks")["records"] == 8
    out = tmp_path / "review"
    result = workflows.publish(path, trust, key, j, out)
    rows = result["workflows"][0]["variants"]
    assert result["policy_result"] == "regression"
    assert [r[s]["score"] for r in rows for s in ("baseline", "subject")] == [
        1,
        None,
        None,
        0,
    ]
    assert [r[s]["status"] for r in rows for s in ("baseline", "subject")] == [
        "passed",
        "manual",
        "execute",
        "failed",
    ]
    assert workflows.verify(out, trust) == result
    page = tmp_path / "explained.html"
    explained = workflows.render_report(out, trust, html=page, explain=True)
    diagnostics = explained.pop("explanation")["variants"]
    assert explained == result
    assert diagnostics[rows[0]["id"]]["subject"]["issues"] == ["manual"]
    assert diagnostics[rows[1]["id"]]["baseline"]["issues"] == ["execute"]
    document = page.read_text()
    assert "Ungraded · manual assessment referral · no test result" in document
    assert "Ungraded · execution requested · no test result from request" in document
    from invarlock.workflows.assessments import verify_observation

    _, _, records = workflows.verify_records(out, trust)
    first = next(iter(records["checks"].values()))["observation"]
    for name in ("material", "method", "plan", "session", "answer", "case"):
        with pytest.raises(ValueError):
            verify_observation({**requests[0], name: digest("other")}, first)

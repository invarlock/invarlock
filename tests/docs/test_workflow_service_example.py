"""Run the hosted workflow guide's preflight without service access."""

import json
import os
import socket
from typing import Any

import pytest

from invarlock.workflows import hosted, hosted_transport
from invarlock.workflows.contracts import digest
from tests.docs.offline.commands import ROOT, block

GUIDE = "docs/user-guide/workflow-review.md"


def test_hosted_workflow_preflight_and_sample_permit(monkeypatch, capsys, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("offline example attempted credential or network access")

    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(hosted_transport, "check_access", forbidden)
    monkeypatch.setattr(hosted_transport, "post", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)

    scope: dict[str, Any] = {}
    exec(block(GUIDE, "workflow-service-permit-v1", "python"), scope)
    method, sizes, permit = capsys.readouterr().out.split("\n", 2)
    guide = (ROOT / GUIDE).read_text(encoding="utf-8")
    assert f"`{method}`" in guide
    assert f"`{sizes}`" in guide
    plan = scope["plan"]
    assert plan["baseline"]["provider"] == "synthetic"
    assert scope["side"]["provider"] == "hosted_chat"
    assert not scope["path"].exists()

    # Check the printed permit with the collector's offline validator.
    path = tmp_path / "subject-permit.json"
    path.write_text(permit, encoding="utf-8")
    reserved = hosted.authorize(plan, digest(plan), "subject", path)
    assert reserved == scope["side"]["max_calls"] == json.loads(permit)["max_calls"]

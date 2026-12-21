"""Report evidence, captured comparisons and example transactions."""

from __future__ import annotations

from pathlib import Path

from invarlock.evaluation_record_contracts.contracts import digest
from invarlock.evaluation_records.templates import example_project
from tests._evaluation_support import build_pack, pack_json


def binary_comparison():
    baseline, subject, policy = example_project("classification")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    snapshot = build_pack(baseline, subject, policy)
    return snapshot, pack_json(snapshot, "report"), policy


def changed_pack():
    a, b, p = example_project("judge")
    p["slices"] = []
    for side in (a, b):
        for i, row in enumerate(side["records"]):
            row["metadata"] = {
                "source_cluster_id": f"private-dialogue-{i // 4}",
                "category": "short" if i < 4 else "long",
            }
            if i < 10:
                row["metadata"]["conversation_id"] = f"private-conversation-{i}"
            row["metadata"]["document_id"] = f"private-document-{i // 8}"
            row["output"] = "private original"
            if i == 39:
                row["output"] = [2**53 + 1, 1.0] if side is a else [2**53, 1]
            if side is b:
                row["scores"]["latency_ms"] = 121 if i < 39 else 20
                if i < 6:
                    row["scores"]["quality"] = 0.5
                    row["output"] = "private fallback"
    return build_pack(a, b, p)


def service_identity(**changes):
    configuration = {"temperature": 0, "instructions": "<script>unsafe()</script>"}
    return {
        "kind": "hosted_service",
        "provider": "example-provider",
        "service": "text-service",
        "deployment": "production",
        "requested_model": "example-8b",
        "observed_model": None,
        "exposed_revision": None,
        "configuration": configuration,
        "configuration_digest": digest(configuration),
        "harness": {
            "name": "existing-harness",
            "version": "1",
            "source_digest": digest({"code": 1}),
        },
        "observation_window": {
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": "2026-01-01T00:01:00Z",
        },
        **changes,
    }


def runs():
    baseline, subject, policy = example_project("classification")
    for run in (baseline, subject):
        run["artifact_digest"] = None
        run["service_identity"] = service_identity()
    subject["service_identity"]["observation_window"] = {
        "started_at": "2026-01-02T00:00:00Z",
        "ended_at": "2026-01-02T00:01:00Z",
    }
    return baseline, subject, policy


def evidence(kind="classification", key=None):
    baseline, candidate, policy = example_project(kind)
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    return build_pack(baseline, candidate, policy, key)


ROOT = Path(__file__).resolve().parents[2]
TRANSACTIONS = ROOT / "examples/evaluator-qualification/signed-transactions"
PUBLIC = ROOT / "public_evidence/evidence"
INSPECT = TRANSACTIONS / "qwen35-inspect-ai/evidence"
HARNESS = TRANSACTIONS / "qwen35-lm-evaluation-harness/evidence"
GGUF = PUBLIC / "qwen3.5-9b-bf16-to-q5-k-m-gguf/evidence"
DIFFERENT_SCHEDULE = PUBLIC / "qwen3.8-27b-bf16-to-q5-k-m-gguf/evidence"

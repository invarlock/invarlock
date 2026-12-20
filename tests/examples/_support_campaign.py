"""Campaign files, plans and simulated capture requests."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path

from cryptography.hazmat.primitives import serialization

from examples.qualification import k2_campaign as campaign


def _key_file(path, key):
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return path


def _tensor_file(path: Path, values: bytes = b"\x80?\x00@"):
    header = json.dumps(
        {"layer.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + values)
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "git_blob": None,
    }


def _ready_plan():
    plan = campaign.draft_plans()[0]
    plan["runtime"]["image_digest"] = "sha256:" + "1" * 64
    plan["runtime"]["build_manifest_digest"] = "sha256:" + "2" * 64
    plan["runtime"]["security_review_digest"] = "sha256:" + "3" * 64
    plan["runtime"]["dependency_inventory_digest"] = "sha256:" + "4" * 64
    plan["runtime"]["source_bundle_digest"] = "sha256:" + "5" * 64
    plan["budget"] = {"maximum_wall_seconds": 3600, "maximum_output_tokens": 400000}
    for index, role in enumerate(("baseline", "candidate")):
        plan["model"][role]["materialized"] = {
            "artifact_digest": "sha256:" + str(index + 6) * 64,
            "tensors": {
                "weight": {"dtype": "BF16", "shape": [1], "sha256": str(index + 7) * 64}
            },
        }
    return plan


def _capture(plan, role, *, wrong=False):
    rows = []
    for case in plan["cases"]:
        answer = case["expected"]
        if not isinstance(answer, str):
            answer = json.dumps(answer)
        rows.append(
            {
                "id": case["id"],
                "request": campaign.request_for(case),
                "response": {
                    "model": "k2-campaign",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "wrong" if wrong else answer,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 10,
                        "total_tokens": 60,
                    },
                },
                "latency_ms": 100,
                "error": None,
            }
        )
    captured = {
        "format": campaign.CAPTURE_FORMAT,
        "plan_digest": campaign.digest(plan),
        "role": role,
        "phase": "decision",
        "runtime": campaign.expected_server_settings(plan, role),
        "native_server_info": campaign.expected_server_settings(plan, role),
        "native_model_info": {
            "model_path": f"/models/{role}",
            "tokenizer_path": f"/models/{role}",
            "model_type": "k2_horizon",
            "architectures": ["K2HorizonForCausalLM"],
            "served_model_name": "k2-campaign",
            "weight_version": plan["model"][role]["materialized"]["artifact_digest"],
        },
        "rows": rows,
    }
    captured["final_native_server_info"] = copy.deepcopy(captured["native_server_info"])
    captured["final_native_model_info"] = copy.deepcopy(captured["native_model_info"])
    return captured


def _transport(plan, role="baseline", *, fail=False, mutate=False):
    calls = []
    observations = 0

    def request(path, payload=None, **kwargs):
        nonlocal observations
        if path == "/server_info":
            observations += 1
            settings = campaign.expected_server_settings(plan, role)
            if mutate and observations > 1:
                settings["dtype"] = "float16"
            return settings
        if path == "/model_info":
            return {
                "model_path": f"/models/{role}",
                "tokenizer_path": f"/models/{role}",
                "model_type": "k2_horizon",
                "architectures": ["K2HorizonForCausalLM"],
                "served_model_name": "k2-campaign",
                "weight_version": plan["model"][role]["materialized"][
                    "artifact_digest"
                ],
            }
        assert path == "/v1/chat/completions"
        calls.append((copy.deepcopy(payload), kwargs))
        if fail:
            raise TimeoutError("test timeout")
        return {
            "model": "k2-campaign",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"content": "review"}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    return request, calls

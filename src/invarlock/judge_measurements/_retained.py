"""Bounded collection records for local and compatible judge providers."""

from __future__ import annotations

import hashlib
from typing import Any, cast

from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.judge_measurement_types import (
    JudgeAnswerBinding,
    JudgeMeasurementPlan,
    JudgeMeasurements,
)

from .contracts import MEASUREMENTS_FORMAT, canonical_payload, expected_trial_id


def planned_trial(
    plan_digest: str, binding: JudgeAnswerBinding, side: str, repetition: int
) -> dict[str, Any]:
    case_id = binding["case_id"]
    return {
        "trial_id": expected_trial_id(plan_digest, case_id, side, repetition),
        "case_id": case_id,
        "side": side,
        "repetition": repetition,
        "answer_sha256": (
            binding["baseline_answer_sha256"]
            if side == "baseline"
            else binding["subject_answer_sha256"]
        ),
        "plan_sha256": plan_digest,
    }


def parse_rating(output: str, plan: JudgeMeasurementPlan) -> dict[str, str | None]:
    try:
        value = parse_json_bytes(output.encode("utf-8"), label="judge completion")
    except ValueError:
        value = None
    ratings = {item["label"]: item["value"] for item in plan["scale"]["ratings"]}
    if (
        isinstance(value, dict)
        and set(value) == {"rating"}
        and isinstance(value["rating"], str)
        and value["rating"] in ratings
    ):
        rating = value["rating"]
        return {"status": "ok", "rating": rating, "value": ratings[rating]}
    return {"status": "invalid", "rating": None, "value": None}


class RetainedTrials:
    """Build one collection result from validated checkpoints and new trials.

    Appended trials are final. Count their encoded bytes only when another
    admission needs that size, so replay of a completed checkpoint does no
    extra serialization of individual array items.
    """

    def __init__(
        self,
        plan: JudgeMeasurementPlan,
        plan_digest: str,
        *,
        profile: str,
        cached: list[dict[str, Any]],
    ) -> None:
        self.result = cast(
            JudgeMeasurements,
            {
                "format": MEASUREMENTS_FORMAT,
                "profile_id": plan["profile_id"],
                "plan_sha256": plan_digest,
                "source_profile": profile,
                "sources": [],
                "trials": [],
                "completeness": {
                    "status": "complete",
                    "expected_trials": plan["schedule"]["expected_trials"],
                    "recorded_trials": 0,
                    "completed_trials": 0,
                },
            },
        )
        self._item_bytes = 0
        self._counted = 0
        self._sources_counted = 0
        for source in cached:
            self.append(source, canonical_payload(source))

    def append(self, source: dict[str, Any], payload: bytes) -> None:
        trial = source["trials"][0]
        self.result["sources"].append(
            {
                "source_id": trial["attempts"][0]["source"]["source_id"],
                "profile": self.result["source_profile"],
                "encoding": "utf-8",
                "byte_size": len(payload),
                "media_type": "application/json",
                "content": payload.decode("utf-8"),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        for trial in source["trials"]:
            self.result["trials"].append(trial)
            counts = self.result["completeness"]
            counts["recorded_trials"] += 1
            if trial["status"] == "complete":
                counts["completed_trials"] += 1
            else:
                counts["status"] = "incomplete"

    def encoded_size(self, *, incomplete: bool = False) -> int:
        """Measure the two growing arrays and the current counts and status."""
        sources, trials = self.result["sources"], self.result["trials"]
        while self._sources_counted < len(sources):
            self._item_bytes += len(canonical_payload(sources[self._sources_counted]))
            self._sources_counted += 1
        while self._counted < len(trials):
            self._item_bytes += len(canonical_payload(trials[self._counted]))
            self._counted += 1

        # The empty brackets are already present. Each array adds one comma
        # between adjacent entries, including when resuming from a checkpoint.
        header = {**self.result, "sources": [], "trials": []}
        if incomplete:
            header["completeness"] = {
                **self.result["completeness"],
                "status": "incomplete",
            }
        separators = max(0, self._counted - 1) + max(0, self._sources_counted - 1)
        return len(canonical_payload(header)) + self._item_bytes + separators

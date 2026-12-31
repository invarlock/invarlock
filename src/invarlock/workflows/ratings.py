"""One frozen masked input per rating. Only the evidence contains the mapping."""

import hashlib
import json
import re
from collections.abc import Iterator
from fractions import Fraction
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator

from invarlock.captured_contracts import atomic_write
from invarlock.evaluation_record_contracts.contracts import (
    EvaluationRecordsError,
    _canonical_chunks,
)
from invarlock.evidence_pack_contract import EvidencePackError
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_publication import _load_private_key
from invarlock.public_contracts import _load_object_contract

from .contracts import (
    PAGE_LIMIT,
    Doc,
    authenticate,
    digest,
    encode,
    fields,
    read,
    require,
    sha256_digest,
    signed,
    validate_machine_member,
)
from .grading import bounded_decimal
from .sessions import parse
from .storage import machine_ballot_bytes, machine_ballots_page_bytes

_MACHINE_TASK = "invarlock/masked-machine-tasks-v1"
_MACHINE_BALLOT = "invarlock/machine-ballot-v1"


def prompt(v: Doc, rubric: str, answer: str | None) -> Doc:
    return {
        "question": v["prompt"],
        "reference": v["reference"],
        "answer": answer,
        "rubric": rubric,
        **({"criteria": v["criteria"]} if "criteria" in v else {}),
    }


def score(value: object) -> Fraction | None:
    if isinstance(value, dict) and set(value) == {"rating"}:
        rating = value["rating"]
        if type(rating) in (int, float) and 0 <= rating <= 1:
            return Fraction(str(rating))
    return None


def trial_score(text: str, *, exact: bool) -> Fraction | None:
    """Read a retained trial. Preserve v1 decoding for historical signed profiles."""
    item = parse(text)
    if not exact:
        return score(item)
    if (
        not isinstance(item, dict)
        or set(item) != {"rating"}
        or type(item["rating"]) not in (int, float)
    ):
        return None
    # JSON integers are exact. Only 0, -0 and 1 can pass the range check,
    # so these spellings also fit the literal and exponent limits.
    if type(item["rating"]) is int:
        return Fraction(item["rating"]) if 0 <= item["rating"] <= 1 else None
    # Only recover the spelling after checking uniqueness, shape and JSON types.
    # The written exponent limit includes subnormal values and bounds expansion.
    token = json.loads(text, parse_float=str, parse_int=str)["rating"]
    try:
        value = bounded_decimal(token, max_exponent=384)
    except ValueError:
        return None
    return value if 0 <= value <= 1 else None


def at_endpoint(row: Doc, target: int) -> bool:
    """V2 rated profiles retain canonical fractions, even at rounded endpoints."""
    if "score_exact" in row:
        return bool(row["score_exact"] == str(target))
    return bool(row["score"] == target)


@cache
def _criterion() -> Draft202012Validator:
    schema = _load_object_contract("workflow_plan.schema.json")
    return Draft202012Validator(schema["$defs"]["criterion"])


def _masked_version(items: Doc) -> str:
    require(isinstance(items, dict) and items, "invalid masked items")
    version = "v1"
    for token, item in items.items():
        require(
            isinstance(token, str)
            and re.fullmatch("sha256:[a-f0-9]{64}", token)
            and isinstance(item, dict),
            "invalid masked item",
        )
        fields(
            item,
            "question reference answer rubric"
            + (" criteria" if "criteria" in item else ""),
        )
        require(
            all(
                isinstance(item[k], str)
                for k in ("question", "reference", "rubric", "answer")
            )
            and 0 < len(item["question"]) <= 1048576
            and 0 < len(item["rubric"]) <= 16384
            and len(item["reference"]) <= 1048576
            and len(item["answer"]) <= 1048576
            and len(item["answer"].encode()) <= 1048576,
            "invalid masked prompt",
        )
        if "criteria" in item:
            version = "v2"
    return version


def _ballot_version(task: Doc) -> str:
    fields(task, "format reviewer items")
    version = _masked_version(task["items"])
    require(
        task["format"] == f"invarlock/masked-tasks-{version}",
        "masked task version mismatch",
    )
    return f"invarlock/workflow-ballot-{version}"


def _criterion_ids(criteria: list[Doc]) -> list[str]:
    require(isinstance(criteria, list) and 1 <= len(criteria) <= 16, "invalid criteria")
    require(all(_criterion().is_valid(c) for c in criteria), "invalid criterion")
    ids = [c["id"] for c in criteria]
    require(len(set(ids)) == len(ids), "duplicate criterion identity")
    return ids


def _decision(item: Doc, value: object, *, signing: bool) -> object:
    if "criteria" not in item:
        require(value is None or score({"rating": value}) is not None, "invalid rating")
        return value
    criteria = item["criteria"]
    require(isinstance(criteria, list) and 1 <= len(criteria) <= 16, "invalid criteria")
    if signing:
        # Signers receive untrusted detached tasks. Verification reconstructs
        # these same items directly from the already validated plan.
        ids = _criterion_ids(criteria)
        if (
            not isinstance(value, dict)
            or len(value) != len(ids)
            or set(value) != set(ids)
        ):
            raise ValueError("incomplete or duplicate criterion identity")
        # The authenticated task pins this order. Bounded arrays keep each
        # decision within the existing 256-byte signed ballot reservation.
        value = [value[name] for name in ids]
    require(
        isinstance(value, list)
        and len(value) == len(criteria)
        and all(mark in ("pass", "fail", "abstain") for mark in value),
        "invalid criterion marks",
    )
    return value


def _rating(value: object) -> object:
    """A demonstrated failure holds even if a different check was undecidable."""
    if not isinstance(value, list):
        return value
    return 0 if "fail" in value else None if "abstain" in value else 1


def observation(value: object) -> Doc:
    row: Doc = {"answer": encode({"rating": _rating(value)}).decode()}
    if isinstance(value, list):
        row["marks"] = value
    return row


def criterion_review(criteria: list[Doc], votes: list[Doc], rating: Doc) -> Doc:
    """Expose differences in reasons even when the whole-answer grades agree."""
    n = rating["repetitions"]
    review: Doc = {}
    machine = any("machine_status" in row for row in votes)
    for i, criterion in enumerate(criteria):
        primary = [row["marks"][i] for row in votes[:n] if "marks" in row]
        review[criterion["id"]] = {
            "primary": [
                row["marks"][i] if "marks" in row else None for row in votes[:n]
            ]
            if machine
            else primary,
            "disagreement": len(set(primary)) > 1,
            "adjudicator": votes[-1]["marks"][i]
            if rating["adjudicator"] and "marks" in votes[-1]
            else None,
        }
    return review


def task_chunks(task: Doc) -> Iterator[bytes]:
    """Canonical assignment bytes, including the newline, without a full buffer."""
    try:
        yield from _canonical_chunks(task)
    except EvaluationRecordsError as exc:
        raise EvidencePackError(str(exc)) from exc


def _task_digest(task: Doc) -> str:
    hasher = hashlib.sha256()
    for chunk in task_chunks(task):
        hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def ballot(tasks: Doc, key: Path, decisions: Doc, output: Path) -> None:
    """Sign complete reviewer decisions separately, including explicit abstentions."""
    private = _load_private_key(key)
    signer = public_key_fingerprint(private.public_key())
    version = _ballot_version(tasks)
    require(
        tasks["reviewer"] == signer
        and isinstance(decisions, dict)
        and set(tasks["items"]) == set(decisions),
        "review assignment differs",
    )
    marks = {
        k: _decision(tasks["items"][k], v, signing=True) for k, v in decisions.items()
    }
    atomic_write(
        output,
        encode(
            signed(
                {
                    "format": version,
                    "tasks": _task_digest(tasks),
                    "decisions": marks,
                },
                private,
            )
        ),
    )


def _machine_tasks(tasks: Doc) -> bool:
    """Check the same signer and page bounds before signing, loading or replay."""
    if not any(
        isinstance(t, dict) and t.get("format") == _MACHINE_TASK for t in tasks.values()
    ):
        return False
    count = 0
    for reviewer, task in tasks.items():
        require(
            isinstance(task, dict) and task.get("format") == _MACHINE_TASK,
            "mixed human and machine tasks",
        )
        fields(task, "format reviewer machine items")
        validate_machine_member(task["machine"])
        require(
            task["reviewer"] == reviewer == task["machine"]["signer"]
            and isinstance(task["items"], dict),
            "machine review assignment differs",
        )
        count += len(task["items"])
    require(
        machine_ballots_page_bytes(count, len(tasks)) <= PAGE_LIMIT,
        "machine ballots exceed page limit",
    )
    return True


def _machine_bindings(task: Doc) -> tuple[str, str]:
    _masked_version(task["items"])
    return _task_digest(task), digest(task["machine"])


def _machine_trials(items: Doc, trials: Doc, *, signing: bool) -> Doc:
    require(
        isinstance(trials, dict) and trials.keys() == items.keys(),
        "machine trials must cover the exact masked assignment",
    )
    result: Doc = {}
    for token, item in items.items():
        trial = trials[token]
        fields(trial, "status response decision")
        status, response, value = trial["status"], trial["response"], trial["decision"]
        require(
            status in ("graded", "abstained", "malformed", "infrastructure")
            and (
                response is None
                if status == "infrastructure"
                else isinstance(response, str)
                and re.fullmatch("sha256:[a-f0-9]{64}", response)
            ),
            "invalid machine status or response digest",
        )
        returned = status in ("graded", "abstained")
        # _decision checks the named criteria when signing returned marks.
        # Even an unavailable trial must bind a well-formed task.
        if "criteria" in item and not (signing and returned):
            _criterion_ids(item["criteria"])
        if returned:
            value = _decision(item, value, signing=signing)
            require(
                (status == "graded") == (_rating(value) is not None),
                "machine status differs from decision",
            )
        else:
            require(value is None, "unavailable machine trial has a decision")
        result[token] = {"status": status, "response": response, "decision": value}
    return result


def machine_ballot(
    tasks: Doc,
    key: Path,
    trials: Doc,
    output: Path,
    *,
    expected_tasks: str,
    expected_machine: str,
) -> None:
    """Sign a complete external panel ballot against two independently approved pins."""
    private = _load_private_key(key)
    signer = public_key_fingerprint(private.public_key())
    require(_machine_tasks({signer: tasks}), "machine review assignment required")
    task_id, machine_id = _machine_bindings(tasks)
    require(
        task_id == expected_tasks and machine_id == expected_machine,
        "machine or masked assignment differs from approval",
    )
    body = {
        "format": _MACHINE_BALLOT,
        "tasks": task_id,
        "machine": machine_id,
        "trials": _machine_trials(tasks["items"], trials, signing=True),
    }
    atomic_write(output, encode(signed(body, private)))


class PromptEncoder:
    """Reuse one canonical string-only prompt across adjacent rating trials."""

    def __init__(self) -> None:
        self._last: Doc | None = None
        self._raw = b""

    def plain(self, item: Doc) -> bytes | None:
        # Never retain mutable values (in particular, lists of criteria).
        if type(item) is not dict or not all(
            type(k) is str and type(v) is str for k, v in item.items()
        ):
            return None
        # Use the ordinary encoder for small jobs and cap the cached
        # representation at about 1.5 MiB even with worst-case escaping.
        if not 1024 <= sum(map(len, item.values())) <= 256 * 1024:
            return None
        if self._last != item:
            snapshot = item.copy()
            self._raw = encode(snapshot, newline=False)
            self._last = snapshot
        return self._raw

    def job(self, job: Doc) -> bytes:
        if type(job) is dict and job.keys() == {"id", "prompt", "reviewer"}:
            raw = self.plain(job["prompt"])
            if raw is not None:
                return b"".join(
                    (
                        b'{"id":',
                        encode(job["id"], newline=False),
                        b',"prompt":',
                        raw,
                        b',"reviewer":',
                        encode(job["reviewer"], newline=False),
                        b"}\n",
                    )
                )
        return encode(job)


def task_header(reviewer: str, *, machine: Doc | None = None) -> Doc:
    task: Doc = {
        "format": "invarlock/masked-tasks-v1",
        "reviewer": reviewer,
        "items": {},
    }
    if machine is not None:
        task.update(format=_MACHINE_TASK, machine=machine.copy())
    return task


def assignments(plan_id: str, jobs: list[Doc], *, panel: Doc | None = None) -> Doc:
    tasks: Doc = {}
    members = {m["signer"]: m for m in panel["members"]} if panel is not None else {}
    prompts = PromptEncoder()
    for job in jobs:
        if panel is not None:
            require(job.get("reviewer") in members, "unassigned machine reviewer")
        if job["prompt"]["answer"] is not None and (reviewer := job.get("reviewer")):
            if reviewer not in tasks:
                tasks[reviewer] = task_header(reviewer, machine=members.get(reviewer))
            items = tasks[reviewer]["items"]
            raw = prompts.plain(job["prompt"])
            if raw is None:
                token = digest([plan_id, job["id"], job["prompt"]])
            else:
                # Same canonical array as above, with the prompt spliced in.
                prefix = encode([plan_id, job["id"]], newline=False)
                token = sha256_digest(b"".join((prefix[:-1], b",", raw, b"]\n")))
            if panel is not None:
                require(token not in items, "duplicate machine assignment")
            items[token] = job["prompt"]
            if panel is None and "criteria" in job["prompt"]:
                tasks[reviewer]["format"] = "invarlock/masked-tasks-v2"
    # Match the canonical task files when an in-memory client iterates items.
    for task in tasks.values():
        task["items"] = dict(sorted(task["items"].items()))
    return tasks


def ballots(root: Path, tasks: Doc) -> Doc:
    if _machine_tasks(tasks):
        return {
            k: read(
                root / f"ballot-{k[7:]}.json", machine_ballot_bytes(len(t["items"]))
            )
            for k, t in tasks.items()
        }
    return {key: read(root / f"ballot-{key[7:]}.json") for key in tasks}


def decisions(tasks: Doc, submitted: Doc) -> Doc:
    require(
        isinstance(submitted, dict) and set(tasks) == set(submitted),
        "missing or unexpected reviewer",
    )
    result: Doc = {}
    machine = _machine_tasks(tasks)
    for reviewer, task in tasks.items():
        if machine:
            require(
                len(encode(submitted[reviewer]))
                <= machine_ballot_bytes(len(task["items"])),
                "machine ballot exceeds reviewer limit",
            )
        body = authenticate(submitted[reviewer], reviewer)
        if machine:
            fields(body, "format tasks machine trials signing_key_fingerprint")
            task_id, machine_id = _machine_bindings(task)
            require(
                body["format"] == _MACHINE_BALLOT
                and body["tasks"] == task_id
                and body["machine"] == machine_id,
                "machine ballot does not match masked assignment",
            )
            trials = _machine_trials(task["items"], body["trials"], signing=False)
            require(result.keys().isdisjoint(trials), "duplicate machine assignment")
            result.update(trials)
            continue
        fields(body, "format tasks decisions signing_key_fingerprint")
        require(
            body["format"] == _ballot_version(task)
            and task["reviewer"] == reviewer
            and body["tasks"] == _task_digest(task)
            and isinstance(body["decisions"], dict)
            and set(body["decisions"]) == set(task["items"]),
            "ballot does not match masked assignment",
        )
        for token, value in body["decisions"].items():
            result[token] = _decision(task["items"][token], value, signing=False)
    return result


def resolve(
    rows: list[Doc], rating: Doc, *, values: list[Fraction | None] | None = None
) -> tuple[Fraction | None, bool]:
    if rows and all(row.get("stop") == "missing_answer" for row in rows):
        return None, False
    if values is None:
        values = [trial_score(r["answer"] or "", exact=False) for r in rows]
    votes = values[: rating["repetitions"]]
    if any("machine_status" in r for r in rows) and None in votes:
        # A third machine can settle a disagreement between returned grades.
        # It cannot fill an omitted observation or supply an abstaining vote.
        return None, len(set(votes) - {None}) > 1
    disputed = len(set(votes)) > 1
    if rating["reviewers"] and (disputed or None in votes):
        return (values[-1] if rating["adjudicator"] else None), True
    if not disputed and votes:
        return votes[0], False
    if None in votes:
        return None, disputed
    return sum((v for v in votes if v is not None), Fraction()) / len(votes), disputed

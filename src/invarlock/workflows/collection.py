"""Durable host admissions, immutable attempt records and replayable checkpoints."""

import os
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import NamedTuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey as SigningKey,
)

from invarlock.captured_contracts import (
    _read_at,
    atomic_write,
    json_object,
    read_file,
    secure_directory,
)
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_publication import _load_private_key

from . import assessments, contracts, ratings, software, storage, volumes
from . import continuous as stream
from .continuous import Controls
from .contracts import (
    PAGE_LIMIT,
    ROLES,
    SIDES,
    Doc,
    authenticate,
    continuous,
    digest,
    encode,
    fields,
    read,
    require,
    sha256_digest,
    signed_bytes,
)
from .providers import (
    DockerWorker,
    OpeningCounts,
    Provider,
    receipt_check,
    run_batch,
    worker,
)
from .schedule import PageDigest, _preflight, jobs, pages, session
from .schedule_facts import audit_admissions
from .sessions import ReplayOpenings, Session


def _check_concurrency(role: str, check_workers: int) -> None:
    require(
        type(check_workers) is int and 1 <= check_workers <= 16,
        "check workers must be an integer from 1 to 16",
    )
    require(
        check_workers == 1 or role == "checks",
        "parallel check workers require the checks stage",
    )


def _check_rows(
    group: list[Doc],
    runner: str,
    fixture: Doc | None,
    observations: Doc | None,
    check_workers: int,
) -> list[Doc]:
    results = dict(observations or {})
    native: deque[Doc] = deque()
    for job in group:
        if "request" in job:
            require(
                job["rule"]["kind"] == "assessment" and job["id"] in results,
                "missing external assessment",
            )
        else:
            require(
                job["rule"]["kind"] in ("defect", "repair", "project"),
                "unexpected native check",
            )
            native.append(job)
    if check_workers == 1 or len(native) < 2:
        for job in native:
            results[job["id"]] = software.observe(
                job["rule"], job["answer"] or "", runner, fixture
            )
    else:
        # One admitted page at a time. Only the host holds the journal, key
        # and external observations. Each task owns one ordered submission.
        pending: dict[Future[Doc], str] = {}
        with ThreadPoolExecutor(max_workers=check_workers) as pool:
            try:
                while native or pending:
                    # Surface completed failures before dispatching another job.
                    if (
                        native
                        and len(pending) < check_workers
                        and not any(t.done() for t in pending)
                    ):
                        job = native.popleft()
                        task = pool.submit(
                            software.observe,
                            deepcopy(job["rule"]),
                            job["answer"] or "",
                            runner,
                            fixture,
                        )
                        pending[task] = job["id"]
                        continue
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for task in done:
                        results[pending.pop(task)] = task.result()
            finally:
                # On an exception, leave the signed admission unresolved.
                # The executor drains already running, isolated invocations.
                for task in pending:
                    task.cancel()
    return [{"id": j["id"], "observation": results[j["id"]]} for j in group]


def _producer(
    plan: Doc,
    role: str,
    group: list[Doc],
    engine: Provider | None,
    fixture: Doc | None,
    votes: Doc,
    plan_id: str,
    observations: Doc | None = None,
    *,
    check_workers: int = 1,
) -> list[Doc]:
    _check_concurrency(role, check_workers)
    if role == "checks":
        return _check_rows(group, plan["runner"], fixture, observations, check_workers)
    active = [
        session(plan, role, j)
        for j in group
        if not j.get("reviewer")
        and ("prompt" not in j or j["prompt"]["answer"] is not None)
    ]
    if active:
        require(engine is not None, "unavailable provider")
        assert engine is not None
        run_batch(engine, active)
    completed = {s.identifier: s.record() for s in active}
    rows = []
    for job in group:
        i = job["id"]
        if job.get("reviewer") and job["prompt"]["answer"] is not None:
            value = votes[digest([plan_id, i, job["prompt"]])]
            machine: Doc = {}
            if "machine_panel" in plan:
                machine = {
                    "machine_status": value["status"],
                    "response": value["response"],
                }
                value = value["decision"]
            rows.append(
                {
                    "id": i,
                    **ratings.observation(value),
                    **machine,
                    "reviewer": job["reviewer"],
                }
            )
        elif i in completed:
            rows.append(completed[i])
        else:
            rows.append({"id": i, "answer": None, "stop": "missing_answer"})
    return rows


def _validate(
    plan: Doc,
    role: str,
    group: list[Doc],
    rows: list[Doc],
    votes: Doc,
    plan_id: str,
    *,
    packed: bool = False,
    openings: ReplayOpenings | None = None,
) -> None:
    require(
        isinstance(rows, list) and len(rows) == len(group), "incomplete workflow shard"
    )
    for index, (job, row) in enumerate(zip(group, rows, strict=True)):
        i = job["id"]
        require(
            isinstance(row, dict) and row.get("id") == i,
            "substituted or misordered case",
        )
        if role == "checks":
            fields(row, "id observation")
            if "request" in job:
                assessments.verify_observation(job["request"], row["observation"])
                assessments.evaluate(
                    job["rule"], job["answer"] or "", row["observation"]
                )
                continue
            software.replay(
                job["rule"], job["answer"] or "", plan["runner"], row["observation"]
            )
        elif job.get("reviewer"):
            require(
                row == _producer(plan, role, [job], None, None, votes, plan_id)[0],
                "reviewer record mismatch",
            )
        elif role == "judge" and job["prompt"]["answer"] is None:
            require(
                row == {"id": i, "answer": None, "stop": "missing_answer"},
                "rating without frozen answer",
            )
        else:
            s = session(plan, role, job)
            if not any(s.tools.values()):
                s.replay_openings = openings
            if packed:
                rows[index] = storage.expand(s, row)
            else:
                s.replay(row)


class _GradingPage(NamedTuple):
    """A private projection for dependent stages of one uninterrupted collection."""

    binding: str
    checkpoint: str
    admissions: tuple[tuple[str, str], ...]
    header: bytes
    answers: tuple[tuple[str, str | None], ...]

    def matches(self, parent: int, raw: bytes, binding: str) -> bool:
        return (
            self.binding == binding
            and self.checkpoint == sha256_digest(raw)
            and all(
                sha256_digest(_read_at(parent, name, PAGE_LIMIT)[0]) == identity
                for name, identity in self.admissions
            )
        )

    def projection(self) -> Doc:
        # Never reuse mutable records, admissions, or receipts across stages.
        header = json_object(self.header, "validated grading inputs")
        header["rows"] = [
            {"id": slot, "answer": answer} for slot, answer in self.answers
        ]
        return header


class Store:
    def __init__(
        self,
        plan: Doc,
        trust: Doc,
        root: Path,
        *,
        key: SigningKey | None = None,
        resources: Path | None = None,
        maximum: int | None = None,
        journal: bool = False,
        control: Path | None = None,
        locations: dict[str, str] | None = None,
        service_calls: int = 0,
    ):
        self.plan = plan
        self.trust = trust
        self.root = root
        self.locations = locations
        self.key = key
        self.control = control
        self.service_calls = service_calls
        self.service_ids: set[tuple[str, str]] = set()
        self.telemetry: Doc = {}
        self.journal = journal or key is not None
        self.admissions: set[str] = set()
        self.resources = resources
        self.maximum = maximum
        self.records: Doc = {}
        self.checkpoint_times: dict[str, tuple[int, int]] = {}
        self.inventory: list[Doc] = []
        self.provenance: Doc = {}
        self.bytes = 0
        self.used = 0
        self.attempts: Doc = {}
        # Fixed deployment strings already live in the plan. Judge prompts
        # are materialized, so retain only the last for adjacent repetitions.
        self._fixed = ReplayOpenings(10_000) if not self.journal else None
        self._judge = ReplayOpenings(1)

    def _path(self, name: str) -> Path:
        if self.locations is None:
            return self.root / name
        require(name in self.locations, "missing volume member")
        return self.root / self.locations[name] / name

    def _observer(self, role: str) -> Doc:
        if role == "checks":
            return {"runner": self.plan["runner"]}
        if "machine_panel" in self.plan:
            return {"runner": self.plan["machine_panel"]["format"]}
        return {"runner": "human"}

    def _retain(self, name: str, raw: bytes) -> None:
        self.bytes += len(raw)
        require(
            len(raw) <= volumes.page_limit(self.plan)
            and self.bytes <= volumes.capacity(self.plan),
            "workflow evidence capacity exceeded",
        )
        self.inventory.append(
            {"name": name, "sha256": sha256_digest(raw), "bytes": len(raw)}
        )

    def _write(self, path: Path, value: Doc) -> bytes:
        assert self.key is not None
        if value.get("format") == storage.REPLIES:
            value = {**value, "rows": [storage.pack(row) for row in value["rows"]]}
        raw = signed_bytes(value, self.key)
        require(
            len(raw) <= volumes.page_limit(self.plan)
            and self.used + len(raw) <= self.plan["limits"]["journal_bytes"],
            "checkpoint capacity exceeded",
        )
        atomic_write(path, raw)
        self.used += len(raw)
        return raw

    def _retries(
        self, stem: str, base: Doc | None, *, admitting: bool = True
    ) -> list[Doc]:
        """Authenticate interrupted attempts, binding the receipt when available."""
        attempts = []
        limits = self.plan["limits"]
        binding = None
        for number in range(1, limits["attempts"] + 1):
            path = self.root / f"{stem}.{number}.start"
            if path.exists():
                old = authenticate(read(path, PAGE_LIMIT), self.trust["signer"])
                if binding is None:
                    binding = digest(base) if base is not None else old.get("binding")
                require(
                    set(old)
                    == {
                        "plan",
                        "binding",
                        "attempt",
                        "started_ns",
                        "signing_key_fingerprint",
                    }
                    and old["plan"] == self.trust["plan"]
                    and type(old["attempt"]) is int
                    and type(old["started_ns"]) is int
                    and isinstance(binding, str)
                    and old["binding"] == binding
                    and old["attempt"] == number
                    and (
                        limits["unresolved"] == "retry_interrupted"
                        or (not admitting and number == 1)
                    ),
                    "uncertain admission cannot be reused",
                )
                attempts.append(
                    {
                        "attempt": number,
                        "started_ns": old["started_ns"],
                        "status": "unresolved",
                    }
                )
                continue
            return attempts
        if admitting:
            raise ValueError("retry allowance exhausted")
        return attempts

    def _admit(self, base: Doc, stem: str) -> list[Doc]:
        attempts = self._retries(stem, base)
        number = len(attempts) + 1
        started = time.time_ns()
        self._write(
            self.root / f"{stem}.{number}.start",
            {
                "plan": self.trust["plan"],
                "binding": digest(base),
                "attempt": number,
                "started_ns": started,
            },
        )
        attempts.append(
            {"attempt": number, "started_ns": started, "status": "completed"}
        )
        return attempts

    def _checkpoint(
        self,
        role: str,
        group: list[Doc],
        base: Doc,
        stem: str,
        votes: Doc,
        *,
        parent: int | None = None,
        grading: dict[str, _GradingPage] | None = None,
        counts: OpeningCounts | None = None,
    ) -> tuple[bytes, Doc]:
        path = self._path(stem + ".json")
        model = self.plan.get(role)
        plan_id = self.trust["plan"]
        raw = (
            read_file(path, PAGE_LIMIT)
            if parent is None
            else _read_at(parent, path.name, PAGE_LIMIT)[0]
        )
        admissions = []
        if (
            grading is not None
            and role in SIDES
            and self.plan[role]["provider"] != "hosted_chat"
            and not any(
                j["case"]["grade"]["kind"] == "assessment"
                or j["case"]["tools"].get("simulator", {}).get("kind") == "operator-v1"
                for j in group
            )
        ):
            # External assessments consume the entire trace. An operator
            # simulator may depend on context outside the immutable plan.
            assert parent is not None and self.journal and self.locations is None
            binding = digest(
                [
                    base,
                    self.trust["signer"],
                    model,
                    self.plan["template"],
                    self.plan["limits"],
                ]
            )
            # A grading projection has no opening history or tokenization.
            prior = grading.get(stem) if counts is None else None
            if prior and prior.matches(parent, raw, binding):
                self.admissions.update(name for name, _ in prior.admissions)
                return raw, prior.projection()
        else:
            grading = None
        body = authenticate(
            contracts.CheckpointWire(raw, path.name), self.trust["signer"]
        )
        fields(
            body,
            "format plan role index jobs attempts ended_ns receipt rows signing_key_fingerprint",
        )
        require(
            encode({k: body[k] for k in base}) == encode(base),
            "checkpoint inputs differ",
        )
        history = body["attempts"]
        require(
            isinstance(history, list)
            and 1 <= len(history) <= self.plan["limits"]["attempts"]
            and (
                len(history) == 1
                or self.plan["limits"]["unresolved"] == "retry_interrupted"
            ),
            "invalid retry schedule",
        )
        for number, attempt in enumerate(history, 1):
            fields(attempt, "attempt started_ns status")
            require(
                type(body["ended_ns"]) is int
                and type(attempt["attempt"]) is int
                and attempt["attempt"] == number
                and type(attempt["started_ns"]) is int
                and attempt["started_ns"] <= body["ended_ns"]
                and attempt["status"]
                == ("completed" if number == len(history) else "unresolved"),
                "invalid attempt",
            )
            if self.journal:
                name = f"{stem}.{number}.start"
                self.admissions.add(name)
                if parent is None or self.locations is not None:
                    marker = read(self.root / name, PAGE_LIMIT)
                else:
                    data = _read_at(parent, name, PAGE_LIMIT)[0]
                    marker = json_object(data, name, canonical=False)
                    if grading is not None:
                        admissions.append((name, sha256_digest(data)))
                admission = authenticate(marker, self.trust["signer"])
                require(
                    type(admission.get("attempt")) is int
                    and type(admission.get("started_ns")) is int
                    and admission
                    == {
                        "plan": plan_id,
                        "binding": digest({**base, "receipt": body["receipt"]}),
                        "attempt": number,
                        "started_ns": attempt["started_ns"],
                        "signing_key_fingerprint": self.trust["signer"],
                    },
                    "admission and checkpoint differ",
                )
        current = body["receipt"]
        if model:
            receipt_check(model, current)
        else:
            require(current == self._observer(role), "runner mismatch")
        rows = body["rows"]
        _validate(
            self.plan,
            role,
            group,
            rows,
            votes,
            plan_id,
            packed=body["format"] == storage.REPLIES,
            openings=self._fixed if role in SIDES else self._judge,
        )
        if model and model["provider"] == "hosted_chat":
            # A service completion is one observation, even when two sessions
            # have identical visible openings. Check across checkpoint pages.
            for row in rows:
                for event in row["events"]:
                    if observation := event["reply"]["service"]:
                        identity = (
                            model["settings"]["service"],
                            observation["completion_id"],
                        )
                        require(
                            identity not in self.service_ids,
                            "repeated service completion",
                        )
                        self.service_ids.add(identity)
        if counts is not None:
            # Authenticated and replayed, including expanded compact pages.
            for row in rows:
                first = row["events"][0]
                counts.check(row["id"], first["history"], first["reply"])
        if grading is not None:
            # Runtime metadata can approach the page limit. Keep large
            # receipts on the ordinary replay path instead of retaining
            # another identical copy for every continuous request.
            header = encode({k: v for k, v in body.items() if k != "rows"})
            if len(header) <= 8192:
                grading[stem] = _GradingPage(
                    binding,
                    sha256_digest(raw),
                    tuple(admissions),
                    header,
                    tuple((row["id"], row["answer"]) for row in rows),
                )
            else:
                grading.pop(stem, None)
        return raw, body

    def _base(
        self, role: str, index: int, group: list[Doc], binding: PageDigest | None = None
    ) -> Doc:
        return {
            "format": storage.REPLIES
            if storage.compact(self.plan) and role != "checks"
            else "invarlock/workflow-checkpoint-v1",
            "plan": self.trust["plan"],
            "role": role,
            "index": index,
            "jobs": digest(group) if binding is None else binding.finish(),
        }

    def _require_ungraded(self, role: str) -> None:
        """Check for dependent work under the journal lock before new inference."""
        if role in SIDES:
            # Either side can contribute to any grading page. Even a lone
            # admission witnesses work on the previously frozen answers.
            require(
                not any(
                    path.name == "ballots.json"
                    or (
                        path.name.startswith(("checks-", "judge-"))
                        and path.suffix in (".start", ".json")
                    )
                    for path in self.root.iterdir()
                ),
                "cannot regenerate deployment answers after grading has started",
            )

    def _journal_pages(self, role: str) -> tuple[set[str], set[str]]:
        """Read both sets under the journal lock. A listing error must stop admission."""
        completed, markers = set(), set()
        prefix = role + "-"
        with os.scandir(self.root) as entries:
            for entry in entries:
                if entry.name.startswith(prefix):
                    if entry.name.endswith(".json"):
                        completed.add(entry.name)
                    elif entry.name.endswith(".start"):
                        markers.add(entry.name)
        return completed, markers

    def _check_pending(self, markers: set[str], stems: Iterator[str]) -> None:
        """Allow interrupted starts only on eligible pages, with no skipped attempts."""
        markers.difference_update(self.admissions)
        for stem in stems:
            for attempt in range(1, self.plan["limits"]["attempts"] + 1):
                marker = f"{stem}.{attempt}.start"
                if marker not in markers:
                    break
                markers.remove(marker)
        require(not markers, "unexpected or non-contiguous admissions")

    def _continuous(
        self, role: str, items: list[Doc], votes: Doc, counts: OpeningCounts | None
    ) -> None:
        """Authenticate all finished slots, including those after a gap, before dispatch."""
        assert self.resources is not None
        plan_id = self.trust["plan"]
        model = self.plan[role]
        indices = {j["id"]: i for i, j in enumerate(items)}
        controls = Controls(self.control, plan_id, role, set(indices))
        drain, cancel = controls.poll()

        def stem(i: int) -> str:
            return f"{role}-{i:06d}"

        completed, markers = self._journal_pages(role)
        # A restored page can be authentic in isolation yet contradict the
        # other pages for this deployment. Check before granting new slots.
        restored: Doc = {}
        audit_partial = (
            role in SIDES
            and len(completed) < len(items)
            and (model["settings"] or {}).get("token_evidence")
        )
        receipt = None
        pending = []
        unfinished = []
        # Pin the ordinary journal for this read pass only. Recheck each
        # file, and close the pin before any new admission or worker launch.
        with (
            secure_directory(self.root)
            if completed and self.locations is None
            else nullcontext()
        ) as parent:
            for i, item in enumerate(items):
                name = stem(i) + ".json"
                if name in completed:
                    completed.remove(name)
                    _, body = self._checkpoint(
                        role,
                        [item],
                        self._base(role, i, [item]),
                        stem(i),
                        votes,
                        parent=parent,
                        counts=counts,
                    )
                    require(
                        receipt is None or receipt == body["receipt"],
                        "mixed runtime receipts",
                    )
                    receipt = body["receipt"]
                    if audit_partial:
                        (row,) = body["rows"]
                        restored[item["id"]] = {
                            **row,
                            "attempts": len(body["attempts"]),
                        }
                    continue
                if stem(i) + ".1.start" in markers:
                    unfinished.append(i)
                if item["id"] not in cancel:
                    pending.append(i)
        require(not completed, "unexpected continuous checkpoint")
        # Check the entire retry schedule before authorizing even one new slot.
        self._check_pending(markers, (stem(i) for i in unfinished))
        if restored:
            audit_admissions(self.plan, {role: restored}, role)
            del restored
        if drain or not pending:
            return
        if self.maximum is not None:
            pending = pending[: self.maximum]
        self._require_ungraded(role)
        for i in unfinished:
            prior = (
                {**self._base(role, i, [items[i]]), "receipt": receipt}
                if receipt is not None
                else None
            )
            self._retries(stem(i), prior)
        with worker(
            model, self.resources, role, self.plan["limits"], openings=counts
        ) as engine:
            if not isinstance(engine, DockerWorker):
                raise ValueError("continuous execution requires offline worker")
            current = engine.receipt
            require(
                receipt is None or current == receipt,
                "worker environment changed during resume",
            )

            def binding(i: int) -> Doc:
                return {**self._base(role, i, [items[i]]), "receipt": current}

            for i in unfinished:
                self._retries(stem(i), binding(i))
            active: dict[int, list[Doc]] = {}
            reserved: dict[int, int] = {}

            def begin(i: int) -> None:
                reserved[i] = storage.reserve(
                    self.plan, role, [items[i]], receipt=current
                )
                require(
                    self.used + sum(reserved.values()) + storage.marker_bytes(self.plan)
                    <= self.plan["limits"]["journal_bytes"],
                    "insufficient journal capacity before admission",
                )
                active[i] = self._admit(binding(i), stem(i))

            def save(i: int, rows: list[Doc]) -> None:
                _validate(self.plan, role, [items[i]], rows, votes, plan_id)
                self._write(
                    self.root / (stem(i) + ".json"),
                    {
                        **binding(i),
                        "attempts": active.pop(i),
                        "ended_ns": time.time_ns(),
                        "rows": rows,
                    },
                )
                del reserved[i]

            def local(i: int) -> None:
                begin(i)
                save(
                    i,
                    _producer(self.plan, role, [items[i]], None, None, votes, plan_id),
                )

            def generate() -> Iterator[Session | stream.LocalSlot]:
                for i in pending:
                    job = items[i]
                    if job.get("reviewer") or (
                        role == "judge" and job["prompt"]["answer"] is None
                    ):
                        yield stream.LocalSlot(job["id"], partial(local, i))
                    else:
                        yield session(self.plan, role, job)

            self.telemetry = stream.run(
                engine,
                model,
                generate(),
                controls,
                lambda s: begin(indices[s.identifier]),
                lambda s: save(indices[s.identifier], [s.record()]),
                self.plan["limits"],
                reserve_continuations=self.plan.get("continuation_priority")
                == "reserve-v1",
            )
            require(not active, "incomplete continuous drain")

    def stage(
        self,
        role: str,
        *,
        execute: bool = False,
        for_collection: bool = False,
        check_workers: int = 1,
        _grading: dict[str, _GradingPage] | None = None,
    ) -> bool:
        require(role in ROLES, "unknown workflow stage")
        items = jobs(self.plan, role, self.records)
        plan_id = self.trust["plan"]
        tasks = (
            ratings.assignments(plan_id, items, panel=self.plan.get("machine_panel"))
            if role == "judge"
            else {}
        )
        votes: Doc = {}
        if tasks:
            name = "ballots.json"
            if execute and not (self.root / name).exists():
                assert self.resources is not None
                submitted = ratings.ballots(self.resources, tasks)
                ratings.decisions(tasks, submitted)
                self._write(self.root / name, {"ballots": submitted, "plan": plan_id})
            raw = read_file(self._path(name), PAGE_LIMIT)
            body = authenticate(json_object(raw, name), self.trust["signer"])
            fields(body, "ballots plan signing_key_fingerprint")
            require(body["plan"] == plan_id, "wrong ballot plan")
            votes = ratings.decisions(tasks, body["ballots"])
            self._retain(name, raw)
        records: Doc = {}
        attempts = []
        model = self.plan.get(role)
        audit_schedule = role in SIDES and (self.plan[role]["settings"] or {}).get(
            "token_evidence"
        )
        if audit_schedule:
            # The compact projection omits peer sets and token observations.
            # Check every page, including a page replaced between stages.
            _grading = None
        engine: Provider | None = None
        receipt: Doc | None = None
        fixture: Doc | None = None
        checks_prepared = False
        prefix_remaining = 0
        markers: set[str] = set()
        streaming = execute and continuous(model)
        # Restored inputs to new grading work need the same guard as a
        # resumed deployment. Publication and historical replay stay separate.
        counts = (
            OpeningCounts.for_side(self.plan, role)
            if execute or for_collection
            else None
        )
        if streaming:
            require(
                not (self.root / "workflow.json").exists(),
                "a published review cannot be a journal",
            )
            self._continuous(role, items, votes, counts)
        elif execute:
            # Validate the completed prefix before making any fresh admission.
            completed, markers = self._journal_pages(role)
            require(
                completed == {f"{role}-{i:06d}.json" for i in range(len(completed))},
                "non-contiguous checkpoint prefix",
            )
            prefix_remaining = len(completed)
        complete = True
        directory: Path | None = None
        parent: int | None = None
        with ExitStack() as stack, ExitStack() as reader:
            binding = None if continuous(model) else PageDigest()
            for index, group in enumerate(pages(self.plan, role, items, binding)):
                stem = f"{role}-{index:06d}"
                path = self._path(stem + ".json")
                if streaming and not path.exists():
                    complete = False
                    continue
                base = self._base(role, index, group, binding)
                if execute and index == 0:
                    require(
                        not (self.root / "workflow.json").exists(),
                        "a published review cannot be a journal",
                    )
                if prefix_remaining:
                    # An existing page must be read and authenticated. A page
                    # that disappears mid-pass cannot become a new admission.
                    prefix_remaining -= 1
                elif execute and not streaming and not path.exists():
                    # Check the whole prefix binding before opening a worker
                    # and each fresh page binding before the next admission.
                    reader.close()
                    directory = None
                    if markers:
                        # Fixed pages run serially. Only the first missing
                        # page can have attempted work outside the prefix.
                        self._check_pending(markers, iter((stem,)))
                    if self.maximum == 0:
                        complete = False
                        break
                    assert self.resources is not None
                    if model and engine is None:
                        self._require_ungraded(role)
                        self._retries(
                            stem,
                            {**base, "receipt": receipt}
                            if receipt is not None
                            else None,
                        )
                        engine = stack.enter_context(
                            worker(
                                model,
                                self.resources,
                                role,
                                self.plan["limits"],
                                openings=counts,
                                service_calls=self.service_calls,
                                service_ids=self.service_ids,
                            )
                        )
                    if role == "checks" and not checks_prepared:
                        if self.plan["runner"] == "synthetic":
                            fixture = software.fixture(self.plan, self.resources)
                        elif self.plan["runner"] is not None:
                            fixture = software.project_resources(
                                self.plan, self.resources
                            )
                        # A function-only plan returns None after a full scan.
                        checks_prepared = True
                    current = engine.receipt if engine else self._observer(role)
                    require(
                        receipt is None or receipt == current,
                        "worker environment changed during resume",
                    )
                    # Reserve space before dispatch; publication checks exact framed bytes.
                    reserve = storage.reserve(
                        self.plan, role, group, receipt=current
                    ) + storage.marker_bytes(self.plan)
                    require(
                        self.used + reserve <= self.plan["limits"]["journal_bytes"],
                        "insufficient journal capacity before admission",
                    )
                    # Fetch and authenticate external results before consuming an
                    # attempt. A missing assessment does not start a CPU job.
                    observations = {}
                    if role == "checks":
                        for job in group:
                            if "request" in job:
                                doc = assessments.observation(
                                    job["request"], self.resources
                                )
                                assessments.evaluate(
                                    job["rule"], job["answer"] or "", doc
                                )
                                observations[job["id"]] = doc
                    admission = {**base, "receipt": current}
                    history = self._admit(admission, stem)
                    try:
                        rows = _producer(
                            self.plan,
                            role,
                            group,
                            engine,
                            fixture,
                            votes,
                            plan_id,
                            observations,
                            check_workers=check_workers,
                        )
                        _validate(self.plan, role, group, rows, votes, plan_id)
                    except (Exception, KeyboardInterrupt):
                        from .hosted import Hosted

                        if isinstance(engine, Hosted) and engine.entries:
                            # Keep a bounded diagnostic in place of this page.
                            # Never add it to the inventory or use it on replay.
                            self._write(
                                self.root / f"{stem}.interrupted",
                                {
                                    "format": "invarlock/hosted-interruption-v1",
                                    "plan": plan_id,
                                    "binding": digest(admission),
                                    "attempt": history[-1]["attempt"],
                                    "started_ns": history[-1]["started_ns"],
                                    "ended_ns": time.time_ns(),
                                    "entries": engine.interrupted(),
                                },
                            )
                        raise
                    self._write(
                        path,
                        {
                            **base,
                            "attempts": history,
                            "ended_ns": time.time_ns(),
                            "receipt": current,
                            "rows": rows,
                        },
                    )
                    if self.maximum is not None:
                        self.maximum -= 1
                # Share the pin across consecutive reads, never across
                # dispatch. Recheck each checkpoint and admission on every pass.
                if path.parent != directory:
                    reader.close()
                    directory = path.parent
                    parent = reader.enter_context(secure_directory(directory))
                raw, body = self._checkpoint(
                    role,
                    group,
                    base,
                    stem,
                    votes,
                    parent=parent,
                    grading=_grading,
                    counts=counts,
                )
                self._retain(path.name, raw)
                current = body["receipt"]
                require(receipt is None or receipt == current, "mixed runtime receipts")
                receipt = current
                rows = body["rows"]
                history = body["attempts"]
                # Retain the collector's signed page clock, independently of
                # any individual reply's monotonic generation duration.
                self.checkpoint_times[path.name] = (
                    min(attempt["started_ns"] for attempt in history),
                    body["ended_ns"],
                )
                for row in rows:
                    records[row["id"]] = {
                        **row,
                        "shard": path.name,
                        "attempts": len(history),
                    }
                attempts.extend(history)
        require(not prefix_remaining, "unexpected checkpoint")
        if markers:
            # A complete fixed stage cannot have any outstanding starts.
            self._check_pending(markers, iter(()))
        if self.journal and self.locations is None and not execute and role in SIDES:
            # Grading, masking and assessment export can all precede publication.
            # Never hand off answers from a partial restoration of this side.
            completed, markers = self._journal_pages(role)
            prefix = role + "-"
            require(
                completed == {k for k in self.checkpoint_times if k.startswith(prefix)}
                and markers == {k for k in self.admissions if k.startswith(prefix)},
                "unexpected deployment checkpoint or admissions",
            )
        require(
            not complete or len(records) == len(items),
            "incomplete or repeated workflow component",
        )
        self.records[role] = records
        if complete and audit_schedule:
            audit_admissions(self.plan, self.records, role)
        self.provenance[role] = receipt
        self.attempts[role] = {
            "batches": len(attempts),
            "unresolved": sum(t["status"] == "unresolved" for t in attempts),
        }
        return complete


@contextmanager
def locked_journal(journal: Path) -> Iterator[None]:
    import fcntl

    with secure_directory(journal) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A process may exit before or after the atomic rename. An active
        # writer can leave the same names, so inspect only under the lock.
        with os.scandir(fd) as entries:
            require(
                not any(e.name.startswith(".invarlock-write-") for e in entries),
                "interrupted journal write. Preserve the journal and inspect "
                "the staging entry before resuming.",
            )
        yield


def collect(
    plan_path: Path,
    trust_path: Path,
    key_path: Path,
    journal: Path,
    role: str,
    *,
    resources: Path | None = None,
    max_batches: int | None = None,
    control: Path | None = None,
    check_workers: int = 1,
    service: Path | None = None,
) -> Doc:
    _check_concurrency(role, check_workers)
    require(
        max_batches is None or (type(max_batches) is int and max_batches > 0),
        "invalid batch limit",
    )
    plan, trust = storage.load_for_collection(plan_path, trust_path, role)
    is_service = role in SIDES and plan[role]["provider"] == "hosted_chat"
    require(
        is_service == (service is not None),
        "a service permit applies to exactly one hosted deployment",
    )
    service_calls = 0
    if service is not None:
        from .hosted import authorize

        service_calls = authorize(plan, trust["plan"], role, service)
    return _collect_stage(
        plan,
        trust,
        key_path,
        journal,
        role,
        resources or plan_path.parent,
        max_batches=max_batches,
        control=control,
        check_workers=check_workers,
        service_calls=service_calls,
    )


def _collect_all(
    plan_path: Path,
    trust_path: Path,
    key_path: Path,
    journal: Path,
    *,
    resources: Path | None = None,
) -> tuple[str, str]:
    """Reuse validated inputs only within one uninterrupted CLI invocation."""

    def inputs() -> tuple[Doc, Doc, tuple[str, str]]:
        # Read and parse anew so a previous stage cannot mutate the inputs
        # of a later one. Keep only digests and the validated canonical size.
        raw = read_file(plan_path, contracts.PLAN_LIMIT)
        pins = read_file(trust_path, 64 * 1024)
        identity = sha256_digest(raw), sha256_digest(pins)
        plan = json_object(raw, plan_path.name, canonical=False)
        trust = json_object(pins, trust_path.name, canonical=False)
        return plan, trust, identity

    root = resources or plan_path.parent
    plan, trust, validated = inputs()
    size = contracts._validated_size(plan, trust)
    require(
        all(plan[side]["provider"] != "hosted_chat" for side in SIDES),
        "hosted collection requires an explicit stage and service permit",
    )
    preflight_plan, signer = trust["plan"], trust["signer"]
    if journal.exists():
        # Refuse a known interruption before starting preflight workers.
        # Each actual stage independently reacquires and checks this lock.
        with locked_journal(journal):
            pass
    _preflight(plan, trust, storage.preflight_projection(plan, size), root, False)
    del plan, trust

    grading: dict[str, _GradingPage] = {}
    for role in ROLES:
        _check_concurrency(role, 1)
        plan, trust, identity = inputs()
        if identity != validated:
            grading.clear()
            size = contracts._validated_size(plan, trust)
            require(trust["plan"] == preflight_plan, "plan changed after preflight")
            require(trust["signer"] == signer, "signer changed after preflight")
            validated = identity
        storage.check_collection_capacity(plan, role, size)
        _collect_stage(plan, trust, key_path, journal, role, root, grading=grading)
        del plan, trust
    return preflight_plan, signer


def _prepare_journal(journal: Path) -> None:
    """Sync each new directory entry before creating a child or admitting work."""
    import os

    # A failed sync may leave the last mkdir visible. Reconfirm that name
    # on retry, including when the whole journal path already exists.
    existing = journal.absolute()
    pending = []
    while not existing.exists():
        pending.append(existing)
        existing = existing.parent
    for path in (existing, *reversed(pending)):
        if path == path.parent:
            continue
        with secure_directory(path.parent) as parent:
            if path != existing:
                os.mkdir(path.name, mode=0o700, dir_fd=parent)
            with secure_directory(path) as child:
                require(
                    os.path.samestat(
                        os.stat(path.name, dir_fd=parent, follow_symlinks=False),
                        os.fstat(child),
                    ),
                    "journal directory changed during creation",
                )
                os.fsync(parent)


def _peer_history(
    store: Store, role: str, names: set[str], grading: dict[str, _GradingPage] | None
) -> None:
    """Check the other deployment before spending work on a restored journal."""
    plan = store.plan
    model = plan[role]
    fixed = not continuous(model)
    completed = {name for name in names if name.endswith(".json")}
    markers = names - completed
    start_count = len(markers)
    if fixed:
        require(
            completed == {f"{role}-{i:06d}.json" for i in range(len(completed))},
            "non-contiguous deployment checkpoint prefix",
        )
    # Use the original page boundaries, including size splits. A valid
    # continuous checkpoint may follow an unfinished or unscheduled slot.
    binding = PageDigest() if fixed else None
    schedule = pages(plan, role, jobs(plan, role, {}), binding)
    audit = (model["settings"] or {}).get("token_evidence")
    counts = OpeningCounts.for_side(plan, role)
    receipt = None
    unfinished: Doc = {}
    restored: Doc = {}
    with secure_directory(store.root) as parent:
        for index, group in enumerate(schedule):
            stem = f"{role}-{index:06d}"
            name = stem + ".json"
            if name not in completed:
                if stem + ".1.start" in markers:
                    unfinished[stem] = store._base(role, index, group, binding)
                if fixed:
                    break
                continue
            completed.remove(name)
            _, body = store._checkpoint(
                role,
                group,
                store._base(role, index, group, binding),
                stem,
                {},
                parent=parent,
                grading=None if audit else grading,
                counts=counts,
            )
            require(
                receipt is None or receipt == body["receipt"], "mixed runtime receipts"
            )
            receipt = body["receipt"]
            if audit:
                for row in body["rows"]:
                    restored[row["id"]] = {**row, "attempts": len(body["attempts"])}
        require(not completed, "unexpected deployment checkpoint")
        store._check_pending(markers, iter(unfinished))
        if any(plan[side]["provider"] == "hosted_chat" for side in SIDES):
            require(not unfinished, "unresolved deployment in hosted review")
        pending = 0
        for stem, base in unfinished.items():
            prior = {**base, "receipt": receipt} if receipt is not None else None
            pending += len(store._retries(stem, prior, admitting=False))
        require(
            pending + len(store.admissions) == start_count,
            "deployment admissions changed",
        )
    if restored:
        audit_admissions(plan, {role: restored}, role)


def _journal_usage(
    store: Store, role: str, grading: dict[str, _GradingPage] | None
) -> int:
    """Account for every journal file before allowing a different stage to start."""
    root, trust = store.root, store.trust
    used = 0
    witnesses: dict[str, str] = {}
    sibling: set[str] = set()
    with os.scandir(root) as entries:
        for entry in entries:
            name = entry.name
            used += entry.stat(follow_symlinks=False).st_size
            if name == "ballots.json":
                continue
            stage, _, tail = name.partition("-")
            if tail.endswith(".interrupted"):
                raise ValueError(
                    "uncertain admission in hosted journal"
                    if stage == role
                    else "inconsistent deployment journal after service interruption"
                )
            require(
                stage in ROLES and tail.endswith((".start", ".json")),
                "unexpected journal entry",
            )
            if role in SIDES and stage in SIDES and role != stage:
                sibling.add(name)
            elif name.endswith(".1.start"):
                witnesses[stage] = min(witnesses.get(stage, name), name)
    for marker in witnesses.values():
        first = authenticate(read(root / marker, PAGE_LIMIT), trust["signer"])
        require(first.get("plan") == trust["plan"], "different journal plan")
    if sibling:
        peer = next(side for side in SIDES if side != role)
        try:
            previous = Store(store.plan, trust, root, journal=True)
            _peer_history(previous, peer, sibling, grading)
            store.service_ids.update(previous.service_ids)
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError("inconsistent deployment journal") from exc
    return used


def _collect_stage(
    plan: Doc,
    trust: Doc,
    key_path: Path,
    journal: Path,
    role: str,
    root: Path,
    *,
    max_batches: int | None = None,
    control: Path | None = None,
    check_workers: int = 1,
    grading: dict[str, _GradingPage] | None = None,
    service_calls: int = 0,
) -> Doc:
    if role in SIDES:
        from .contracts import cases
        from .functions import require_simulator

        for _, _, _, v in cases(plan):
            if "functions" in v["tools"]:
                require_simulator(v)
    if control is not None:
        from invarlock.captured_contracts import require_outside

        require(
            role in (*SIDES, "judge") and continuous(plan.get(role)),
            "control requires a continuous deployment or judge stage",
        )
        require_outside(control, journal)
    key = _load_private_key(key_path)
    require(
        public_key_fingerprint(key.public_key()) == trust["signer"],
        "collector key not authorized",
    )
    _prepare_journal(journal)
    with locked_journal(journal):
        store = Store(
            plan,
            trust,
            journal,
            key=key,
            resources=root,
            maximum=max_batches,
            control=control,
            service_calls=service_calls,
        )
        store.used = _journal_usage(store, role, grading)
        if role not in SIDES:
            for side in SIDES:
                store.stage(side, for_collection=True, _grading=grading)
        if role == "mask":
            tasks = ratings.assignments(
                trust["plan"],
                jobs(plan, "judge", store.records),
                panel=plan.get("machine_panel"),
            )
            for reviewer, task in tasks.items():
                atomic_write(
                    root / f"tasks-{reviewer[7:]}.json", ratings.task_chunks(task)
                )
            return {"assignments": len(tasks)}
        completed = store.stage(
            role,
            execute=True,
            check_workers=check_workers,
            _grading=grading if role in SIDES else None,
        )
        return {
            "role": role,
            "complete": completed,
            "journal_bytes": store.used,
            "plan": trust["plan"],
            "records": len(store.records.get(role, {})),
            "attempts": store.attempts,
            **({"scheduler": store.telemetry} if store.telemetry else {}),
        }

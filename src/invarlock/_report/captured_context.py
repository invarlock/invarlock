"""Bounded comparisons of model, service and prompt context in captured runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast

from invarlock.evaluation_record_contracts.contracts import digest


def _configuration_preview(value: Any) -> dict[str, Any]:
    """Bound advanced configuration display without copying its full subtrees."""
    remaining = 128

    def text(item: Any, depth: int) -> str:
        nonlocal remaining
        if remaining == 0:
            return "… node budget reached"
        remaining -= 1
        if isinstance(item, str):
            shortened = item[:256]
            if len(item) > 256:
                shortened += f"… ({len(item)} characters; preview)"
            return json.dumps(shortened, ensure_ascii=False)
        if isinstance(item, (dict, list)):
            if depth >= 6:
                return "… depth limit reached"
            parts = []
            children = item.items() if isinstance(item, dict) else enumerate(item)
            for key, child in children:
                if remaining == 0:
                    parts.append("… node budget reached")
                    break
                prefix = text(key, depth + 1) + ": " if isinstance(item, dict) else ""
                parts.append(prefix + text(child, depth + 1))
            opening, closing = ("{", "}") if isinstance(item, dict) else ("[", "]")
            if not parts:
                return opening + closing
            indentation = "  " * (depth + 1)
            return (
                opening
                + "\n"
                + indentation
                + (",\n" + indentation).join(parts)
                + "\n"
                + "  " * depth
                + closing
            )
        return json.dumps(item, allow_nan=False, ensure_ascii=False)

    return {
        "preview_only": True,
        "limits": {"depth": 6, "nodes": 128, "string_characters": 256},
        "text": text(value, 0),
        "note": "Display preview, not a replacement configuration. Full configuration remains in evidence under the original policy binding.",
    }


def _policy_preview(policy: dict[str, Any]) -> dict[str, Any]:
    return {
        **policy,
        "metrics": [
            {**metric, "configuration": _configuration_preview(metric["configuration"])}
            for metric in policy["metrics"]
        ],
    }


def _short_context(value: str, limit: int = 256) -> str:
    return value if len(value) <= limit else value[:limit] + "… (truncated)"


def _common_context(
    records: list[dict[str, Any]], key: str, container: str = "context"
) -> tuple[str | None, str]:
    first = None
    present = 0
    mixed = False
    for record in records:
        context = record.get(container)
        value = context.get(key) if isinstance(context, dict) else None
        if isinstance(value, str) and value.strip():
            present += 1
            if first is None:
                first = value
            elif first != value:
                mixed = True
    if not present:
        return None, "Unavailable in recorded context"
    if mixed or present != len(records):
        return None, "Mixed or incomplete across records"
    return first, _short_context(cast(str, first))


def _context_summary(
    records: list[dict[str, Any]], key: str, container: str = "metadata"
) -> str:
    """Distinguish a complete multi-value field from absent or partial context."""
    values: set[str] = set()
    present = 0
    for record in records:
        context = record.get(container)
        value = context.get(key) if isinstance(context, dict) else None
        if isinstance(value, str) and value.strip():
            present += 1
            values.add(value)
    if not present:
        return "Unavailable in recorded context"
    if present != len(records):
        return "Mixed or incomplete across records"
    if len(values) == 1:
        return _short_context(next(iter(values)))
    visible = ", ".join(_short_context(value, 96) for value in sorted(values)[:8])
    if len(values) > 8:
        visible += f", … ({len(values):,} values)"
    return "Multiple recorded values: " + visible


def _model_from_record(record: dict[str, Any]) -> dict[str, str] | None:
    """Reconcile the upstream and Langfuse identities within one record."""
    context = record.get("context")
    if not isinstance(context, dict):
        return None
    langfuse = context.get("langfuse")
    result = langfuse.get("item_result") if isinstance(langfuse, dict) else None
    item = result.get("item") if isinstance(result, dict) else None
    found = None
    for source in (context.get("upstream_record"), item):
        metadata = source.get("metadata") if isinstance(source, dict) else None
        if not isinstance(metadata, dict):
            continue
        execution = metadata.get("invarlock_model_execution")
        if execution is None:
            continue
        model = execution.get("model") if isinstance(execution, dict) else None
        if not isinstance(model, dict):
            return None
        selected = {}
        for key in ("id", "revision", "artifact_digest"):
            value = model.get(key)
            if not isinstance(value, str) or not value.strip():
                return None
            selected[key] = value
        if found is not None and selected != found:
            raise ValueError(
                "recorded model execution identities contradict each other"
            )
        found = selected
    return found


def _recorded_model_identity(
    run: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, str] | None:
    """Read the model identity bound by maintained capture adapters.

    Require a complete, consistent identity across the run. Check the artifact
    and any shallow display fields even if some records omit the identity.
    """

    identity = None
    complete = True
    mixed = False
    for record in records:
        candidate = _model_from_record(record)
        if candidate is None:
            complete = False
        elif identity is None:
            identity = candidate
        elif candidate != identity:
            # Contradictions within a later record take precedence.
            mixed = True
    if identity is None:
        return None
    if mixed:
        raise ValueError("recorded model identities differ across records")
    artifact = run.get("artifact_digest")
    if not isinstance(artifact, str):
        return None
    if artifact != identity["artifact_digest"]:
        raise ValueError("recorded model identity contradicts the attributed artifact")
    for key, context_key in (("id", "model_id"), ("revision", "model_revision")):
        for record in records:
            context = record.get("context")
            if not isinstance(context, dict) or context_key not in context:
                continue
            shallow = context[context_key]
            if not isinstance(shallow, str) or not shallow.strip():
                raise ValueError("recorded model identity has invalid shallow context")
            if shallow != identity[key]:
                raise ValueError("recorded model identity contradicts shallow context")
    return identity if complete else None


def _effective_messages(
    records: list[dict[str, Any]],
    source: str = "effective_messages",
) -> dict[str, tuple[tuple[str, str], ...]] | None:
    indexed = {}
    for record in records:
        context = record.get("context")
        container = context
        if source == "http_request":
            observation = (
                context.get("http_observation") if isinstance(context, dict) else None
            )
            container = (
                observation.get("request") if isinstance(observation, dict) else None
            )
        messages = (
            container.get(
                "messages" if source == "http_request" else "effective_messages"
            )
            if isinstance(container, dict)
            else None
        )
        if not isinstance(messages, list) or not messages:
            return None
        parsed = []
        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not message["role"].strip()
                or not isinstance(message.get("content"), str)
                or set(message) != {"role", "content"}
            ):
                return None
            parsed.append((message["role"], message["content"]))
        identity = record.get("id")
        if not isinstance(identity, str) or not identity or identity in indexed:
            return None
        indexed[identity] = tuple(parsed)
    return indexed


def _prompt_roles(messages: dict[str, tuple[tuple[str, str], ...]] | None) -> str:
    if not messages:
        return "Unavailable in recorded context"
    first = tuple(role for role, _ in next(iter(messages.values())))
    if any(tuple(role for role, _ in row) != first for row in messages.values()):
        return "Mixed across records"
    visible = " → ".join(_short_context(role, 32) for role in first[:8])
    if len(first) > 8:
        visible += " → … (truncated)"
    return visible


def _prompt_change(
    baseline: dict[str, tuple[tuple[str, str], ...]] | None,
    subject: dict[str, tuple[tuple[str, str], ...]] | None,
    source: str = "effective_messages",
) -> tuple[str, tuple[tuple[str, Any], ...]]:
    description = (
        "HTTP request messages" if source == "http_request" else "effective messages"
    )
    if not baseline or not subject or baseline.keys() != subject.keys():
        return (
            "Prompt comparison unavailable in this report projection: no complete, uniquely paired supported message view is available.",
            (),
        )
    changed = sum(baseline[key] != subject[key] for key in baseline)
    if not changed:
        return (
            f"Recorded {description} are unchanged across all {len(baseline):,} paired cases.",
            (),
        )
    common = None
    for key, before in baseline.items():
        after = subject[key]
        if (
            len(after) != len(before) + 1
            or after[0][0] != "system"
            or after[1:] != before
        ):
            break
        instruction = after[0][1]
        if common is None:
            common = instruction
        elif common != instruction:
            break
    else:
        text = cast(str, common)
        detail = {
            "source": (
                "Recorded context.http_observation.request.messages; not hidden backend instructions or an effective internal prompt"
                if source == "http_request"
                else "Evaluator-recorded context.effective_messages; not execution attestation"
            ),
            "paired_cases_checked": len(baseline),
            "system_instruction": text[:4096],
            "characters": len(text),
            "truncated": len(text) > 4096,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "note": "Full messages remain in the captured run records. User messages are not expanded here.",
        }
        return (
            f"The candidate adds the same system instruction across all {len(baseline):,} paired cases; all other {description} are unchanged.",
            (("Recorded added system instruction", detail),),
        )
    return (
        f"Recorded {description} differ in {changed:,} of {len(baseline):,} paired cases; the change is not one uniform added system instruction.",
        (),
    )


@dataclass(frozen=True)
class _RunIdentity:
    description: str
    model: dict[str, str] | None = None
    key: str | None = None
    service: dict[str, Any] | None = None
    context: tuple[tuple[str, str], ...] = ()
    details: tuple[tuple[str, Any], ...] = ()


def _artifact_identity(run: dict[str, Any]) -> _RunIdentity:
    records = run["records"]
    model_key, key_label = _common_context(records, "model_key")
    recorded_model = _recorded_model_identity(run, records)
    if recorded_model is None:
        model_id, id_label = _common_context(records, "model_id")
    else:
        model_id = recorded_model["id"]
        id_label = _short_context(model_id)
    if model_id is not None:
        identity = "Recorded model ID: " + id_label
    elif model_key is not None:
        identity = "Recorded model key: " + key_label
    else:
        identity = "Recorded run: " + _short_context(str(run["run_id"]), 128)
    return _RunIdentity(identity, model=recorded_model, key=model_key)


def _service_identity(service: dict[str, Any], label: str) -> _RunIdentity:
    requested = _short_context(service["requested_model"])
    observed = _short_context(service["observed_model"] or "")
    deployment = _short_context(service["deployment"])
    identity = (
        "Observed model: " + observed if observed else "Requested model: " + requested
    )
    identity += " · Deployment: " + deployment
    harness = service["harness"]
    window = service["observation_window"]
    context = tuple(
        (label + " " + key, value)
        for key, value in (
            ("provider", _short_context(service["provider"])),
            ("service", _short_context(service["service"])),
            ("deployment", deployment),
            ("requested model", requested),
            ("observed model", observed or "Not exposed"),
            (
                "exposed revision",
                _short_context(service["exposed_revision"] or "Not exposed"),
            ),
            (
                "observation window",
                f"{window['started_at']} → {window['ended_at']}",
            ),
            (
                "service provenance",
                "Captured service declaration. Model weights are not identified.",
            ),
            (
                "service harness",
                _short_context(f"{harness['name']} {harness['version']}"),
            ),
        )
    )
    preview = _configuration_preview(service["configuration"])
    preview["note"] = (
        "Full declared configuration remains in the captured run. Its digest identifies the declaration."
    )
    return _RunIdentity(
        identity,
        service=service,
        context=context,
        details=((label + " declared service configuration", preview),),
    )


def _run_context(
    run: dict[str, Any],
    label: str,
    identity: _RunIdentity,
    message_source: str,
    indexed: dict[str, tuple[tuple[str, str], ...]] | None,
) -> tuple[tuple[str, str], ...]:
    records = run["records"]
    source = run.get("source")
    evaluator = (
        _short_context(f"{source['name']} {source['version']}")
        if isinstance(source, dict)
        and isinstance(source.get("name"), str)
        and isinstance(source.get("version"), str)
        else "Unavailable in recorded run"
    )
    recorded_context: tuple[tuple[str, str], ...] = (
        (label + " evaluator", evaluator),
        (
            label + " model revision",
            _short_context(identity.model["revision"])
            if identity.model is not None
            else _common_context(records, "model_revision")[1],
        ),
        (label + " capture role", _common_context(records, "role")[1]),
        (
            label + " workflow",
            _common_context(records, "workflow", "metadata")[1],
        ),
        (
            label + " dataset",
            _context_summary(records, "dataset"),
        ),
        (label + " records", f"{len(records):,}"),
        (
            label
            + (
                " HTTP request message roles"
                if message_source == "http_request"
                else " effective message roles"
            ),
            _prompt_roles(indexed),
        ),
    )
    if identity.service is not None:
        harness = identity.service["harness"]
        source_is_harness = isinstance(source, dict) and all(
            source.get(key) == harness[key] for key in ("name", "version")
        )
        recorded_context = tuple(
            (key, value)
            for key, value in recorded_context
            if value != "Unavailable in recorded context"
            and not (key == label + " evaluator" and source_is_harness)
        )
    return recorded_context


def _identity_change(left: _RunIdentity, right: _RunIdentity) -> str:
    """Compare service declarations, complete model bindings or fallback labels."""
    if left.service is not None and right.service is not None:
        changed = [
            key.replace("_", " ")
            for key in (
                "provider",
                "service",
                "deployment",
                "requested_model",
                "observed_model",
                "exposed_revision",
                "configuration",
                "harness",
            )
            if left.service[key] != right.service[key]
        ]
        model = (
            "Declared service fields differ: " + ", ".join(changed) + "."
            if changed
            else "Declared service and configuration fields are unchanged across the recorded observation windows."
        )
        return (
            model
            + " This comparison does not identify the cause of an observed performance change or establish identical hidden weights."
        )
    if left.service is not None or right.service is not None:
        return "The runs use different identity profiles: a model artifact and a hosted service. The service declaration does not identify model weights."
    if left.model is not None and right.model is not None:
        if left.model == right.model:
            return (
                "Both runs record model ID "
                + _short_context(left.model["id"])
                + " at the same revision and attributed artifact. Verification checks the retained identity bindings; the report does not reexecute the model."
            )
        return "The runs record different model IDs, revisions or attributed artifacts. Verification checks these retained identity bindings; the report does not reexecute either model."
    if left.key is not None and left.key == right.key:
        return (
            "Both runs record model key "
            + _short_context(left.key)
            + ". This does not establish identical model weights or revisions."
        )
    if left.key is not None and right.key is not None:
        return "The runs record different model keys; these labels do not establish checkpoint identities."
    return "Model-key comparison is unavailable because recorded values are missing or mixed."


def _captured_context(
    inputs: dict[str, dict[str, Any]],
) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[str, ...],
    tuple[tuple[str, Any], ...],
]:
    subjects = []
    context = [("Evaluation mode", "Captured evaluator outputs")]
    identities = []
    sides = ("baseline", "subject")
    messages = [_effective_messages(inputs[side]["records"]) for side in sides]
    message_source = "effective_messages"
    if not messages[0] or not messages[1] or messages[0].keys() != messages[1].keys():
        requests = [
            _effective_messages(inputs[side]["records"], "http_request")
            for side in sides
        ]
        if requests[0] and requests[1] and requests[0].keys() == requests[1].keys():
            messages = requests
            message_source = "http_request"
    for side, indexed in zip(sides, messages, strict=True):
        run = inputs[side]
        label = side.title()
        service = run.get("service_identity")
        identity = (
            _artifact_identity(run)
            if service is None
            else _service_identity(service, label)
        )
        identities.append(identity)
        subjects.append((label, identity.description))
        context.extend(identity.context)
        context.extend(_run_context(run, label, identity, message_source, indexed))
    left, right = identities
    if left.service is not None or right.service is not None:
        context.append(
            (
                "Measurement scope",
                "Verification checks retained observations; it does not remeasure the service.",
            )
        )
    model = _identity_change(left, right)
    prompt, details = _prompt_change(messages[0], messages[1], source=message_source)
    if message_source == "http_request":
        context.append(
            (
                "Prompt observation scope",
                "Recorded HTTP request messages; these do not establish hidden backend instructions or the service's effective internal prompt.",
            )
        )
    return (
        tuple(subjects),
        tuple(context),
        (model, prompt),
        (*details, *left.details, *right.details),
    )


def _captured_identities(
    inputs: dict[str, dict[str, Any]],
    *,
    checked_digests: tuple[str, str] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Use snapshot digests only for validated runs in baseline, subject order."""
    identities: list[tuple[str, str]] = []
    for index, role in enumerate(("baseline", "subject")):
        run = inputs[role]
        label = role.title()
        source = run["source"]
        identities.append((label + " run", run["run_id"]))
        run_digest = digest(run) if checked_digests is None else checked_digests[index]
        identities.append((label + " run digest", run_digest))
        if "service_identity" in run:
            service = run["service_identity"]
            identities.append((label + " service identity", digest(service)))
        else:
            identities.append((label + " attributed artifact", run["artifact_digest"]))
        identities.append(
            (label + " evaluator", f"{source['name']} {source['version']}")
        )
        if "service_identity" in run:
            identities.extend(
                (
                    (label + " service configuration", service["configuration_digest"]),
                    (label + " harness source", service["harness"]["source_digest"]),
                )
            )
    return tuple(identities)

"""Terminal output for the three evaluation families and captured metrics."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console

from invarlock.cli.guidance import show_command, terminal_value

if TYPE_CHECKING:
    from invarlock.cli.evaluation_workflow import EvaluationOutcome
    from invarlock.evaluation_transaction import EvaluationPreflightResult
    from invarlock.judge_measurements.workflow import JudgeWorkflowResult


def print_setup_result(console: Console, result: dict[str, Any]) -> None:
    """Show the validated setup details and next steps for a new starter."""
    if not result["ok"]:
        for error in result["errors"]:
            console.print(f"FAIL {terminal_value(error)}")
            if "exist" in error:
                console.print("Choose a new destination and keep the existing files.")
        return

    details = result["details"]
    assert details is not None
    for key, value in details.items():
        console.print(f"{terminal_value(key)}: {terminal_value(value)}")
    if result["action"] != "init":
        return
    if details["example"] == "native-judge":
        console.print(
            "Read README.md in the new directory before configuring the models and judge."
        )
        return

    console.print("Run these commands here to review the synthetic results offline.")
    show_command(console, "evaluate", Path(details["request"]), "--unsigned")
    artifacts = Path(details["directory"]) / "artifacts"
    show_command(
        console,
        "report",
        artifacts / "evidence",
        "--html",
        str(artifacts / "report.html"),
    )


def _print_judge_schedule(
    console: Console, plan: dict[str, Any], matching_input_cases: int | None = None
) -> None:
    cases = plan.get("cases")
    trials = plan.get("planned_trials")
    if not cases or not trials:
        return
    # Validated plans schedule the same number of trials on each of two sides.
    ratings = trials // (2 * cases)
    unit = "rating" if ratings == 1 else "ratings"
    console.print(f"Scheduled · {ratings} {unit} per answer on each side.")
    console.print(
        "One rating cannot show variation within a side. That takes at least 2."
        if ratings == 1
        else "Two or more ratings can reveal variation for the same answer."
    )
    console.print(
        "Repeats do not add independent units.\n"
        "Prioritize more independent units for tighter guaranteed bounds."
    )
    if matching_input_cases:
        noun = "case" if cases == 1 else "cases"
        console.print(
            f"Same answer and normalized judge request on both sides · {matching_input_cases:,} of {cases:,} {noun}."
        )
        check = (
            "Confirm the intended pairing before collection."
            if plan.get("collection_available")
            or plan.get("execution_mode") == "judge_collect"
            else "Check that this pairing was intentional."
        )
        console.print(f"Both sides are still required. {check}")


def _print_judge_precision(console: Console, precision: dict[str, Any] | None) -> None:
    if precision is None:
        return
    if not precision["minimum_units_met"]:
        count = precision["independent_units"]
        unit = "unit" if count == 1 else "units"
        console.print(
            f"The plan has {count} independent {unit}. "
            f"The policy requires at least {precision['minimum_units']}."
        )
    for key, label in (
        ("paired_effect", "Paired effect"),
        ("subject_score", "Subject score"),
    ):
        row = precision[key]
        if row.get("role") == "descriptive":
            continue
        status = {
            "within_limit": "meets the width limit for all scores",
            "unattainable": "cannot meet the width limit",
            "not_guaranteed": "width limit is not guaranteed",
        }[row["status"]]
        console.print(
            f"{label} precision: {status}; width <= {row['maximum_width_upper_bound']}; "
            f"policy limit {precision['maximum_interval_width']}."
        )
        needed = row["units_for_guaranteed_width"]
        if needed is None:
            console.print(
                f"No guarantee within the {precision['unit_search_limit']}-unit plan limit."
            )
        else:
            console.print(f"Independent units for guaranteed width: {needed}.")
    console.print(
        "Precision assumes complete collection and independent units; it does not predict acceptance."
    )


def print_captured_metrics(
    console: Console, metrics: tuple[dict[str, Any], ...]
) -> None:
    # Keep the recorded order within each group. Show unresolved results first.
    for metric in sorted(metrics, key=lambda item: item["decision"] == "pass"):
        name = terminal_value(metric["name"])
        scope = terminal_value(metric["slice"])
        decision = terminal_value(metric["decision"])
        console.print(
            f"{name} / {scope}: {decision}\n"
            f"  {metric['usable_count']} usable pair{'s' if metric['usable_count'] != 1 else ''} · "
            f"{metric['missing_count']} missing result{'s' if metric['missing_count'] != 1 else ''}"
        )
        if metric["reasons"]:
            reasons = "; ".join(terminal_value(v) for v in metric["reasons"])
            console.print(f"  Recorded reasons: {reasons}")


def _print_judge(
    console: Console, result: JudgeWorkflowResult, *, preflight: bool
) -> None:
    payload = result.payload
    if preflight:
        console.print(
            "Judge preflight complete"
            if payload["ready"]
            else "Judge preflight needs inputs"
        )
        if payload["cases"] is not None:
            console.print(
                f"Cases: {payload['cases']}; independent units: {payload['independent_units']}; planned trials: {payload['planned_trials']}; maximum attempts: {payload['maximum_attempts']}"
            )
        _print_judge_schedule(console, payload, result.matching_input_cases)
        judge = payload.get("judge")
        if isinstance(judge, dict):
            console.print(
                f"Judge: {terminal_value(judge['requested_model'])}", markup=False
            )
        if payload.get("budgets") is not None:
            console.print(
                f"Collection budgets: {terminal_value(str(payload['budgets']))}",
                markup=False,
            )
        capacity = payload.get("budget_capacity")
        if isinstance(capacity, dict):
            console.print(
                f"Maximum admitted calls: {capacity['maximum_admitted_calls']}; "
                f"full plan reserved: {'yes' if capacity['full_plan_reserved'] else 'no'}"
            )
        _print_judge_precision(console, payload.get("precision"))
        for error in payload["errors"]:
            console.print(terminal_value(error), markup=False)
        console.print("No model calls, signing, or publication were performed.")
        if payload.get("next_action"):
            console.print(
                f"Next: {terminal_value(payload['next_action'])}", markup=False
            )
    else:
        console.print("Bounded judge evidence created", style="bold")
        console.print(f"Recorded policy result: {payload['decision']}")
        console.print(f"Authentication: {payload['authentication']}")
        console.print("Independent verification: not performed")
        console.print(f"Evidence: {terminal_value(payload['evidence'])}", markup=False)
        show_command(console, "report", Path(payload["evidence"]))


def _print_native_preflight(
    console: Console, result: EvaluationPreflightResult, outcome: EvaluationOutcome
) -> None:
    console.print("Preflight complete", style="bold")
    console.print(
        f"Mode: {result.execution_mode}; paired records: {result.record_count}"
    )
    console.print(
        f"Evidence destination: {terminal_value(result.output)}",
        soft_wrap=True,
    )
    console.print(f"Validated checks: {len(result.checks)}")
    if result.judge is not None:
        judge = result.judge
        console.print(
            f"Judge: {terminal_value(judge['judge']['requested_model'])}",
            markup=False,
        )
        console.print(
            f"Independent units: {judge['independent_units']}; planned judge trials: {judge['planned_trials']}"
        )
        _print_judge_schedule(console, judge)
        console.print(
            f"Collection budgets: {terminal_value(str(judge['budgets']))}",
            markup=False,
        )
        _print_judge_precision(console, judge.get("precision"))
    if outcome.profile_context is not None and outcome.launch is not None:
        if outcome.profile is not None:
            console.print(f"Runtime profile: {terminal_value(outcome.profile.digest)}")
        else:
            console.print("Runtime configuration: resolved")
        console.print(f"Container engine: {terminal_value(outcome.launch.engine)}")
        for side in ("baseline", "subject"):
            resolved_side = getattr(outcome.launch, side)
            console.print(
                f"{side.capitalize()}: {terminal_value(resolved_side.image_ref)}; "
                f"device {terminal_value(resolved_side.device)}; "
                f"entrypoint {terminal_value(resolved_side.entrypoint)}"
            )
        limits = outcome.launch.worker_limits
        console.print(
            f"Each worker: {limits.cpus} CPUs; {limits.memory_mib} MiB; "
            f"user {terminal_value(limits.user)}"
        )
        for field, source in outcome.profile_context.sources.items():
            console.print(f"  {terminal_value(field)}: {terminal_value(source)}")
    console.print("No execution or publication was performed")
    console.print("Next: run the same evaluate command without --preflight.")


def print_evaluation(
    console: Console, outcome: EvaluationOutcome, *, preflight: bool
) -> None:
    """Render an outcome without changing the command's exit status."""
    from invarlock.captured_evaluation import (
        CapturedEvaluationPreflightResult,
        CapturedEvaluationTransactionResult,
    )
    from invarlock.evaluation_transaction import (
        EvaluationPreflightResult,
        EvaluationTransactionResult,
    )
    from invarlock.judge_measurements.workflow import JudgeWorkflowResult

    result = outcome.result
    if isinstance(result, JudgeWorkflowResult):
        _print_judge(console, result, preflight=preflight)
    elif outcome.request_mode == "captured":
        if preflight:
            assert isinstance(result, CapturedEvaluationPreflightResult)
            console.print("Preflight complete", style="bold")
            console.print(
                f"Mode: {result.execution_mode}; paired records: {result.record_count}"
            )
            console.print(
                f"Requested authentication: {result.requested_authentication}"
            )
            console.print(
                "No execution, signing, scoring, or publication was performed"
            )
            console.print("Next: run the same evaluate command without --preflight.")
        else:
            assert isinstance(result, CapturedEvaluationTransactionResult)
            console.print("Captured evidence created", style="bold")
            console.print(f"Recorded policy result: {result.policy_verdict}")
            console.print(
                "Signing: Signed evidence"
                if result.authentication == "signed"
                else "Signing: Unsigned local evidence"
            )
            console.print("Independent verification: not performed")
            print_captured_metrics(console, result.metric_summaries)
            console.print(f"Evidence: {terminal_value(result.evidence_path)}")
            show_command(console, "report", Path(result.evidence_path))
    elif preflight:
        assert isinstance(result, EvaluationPreflightResult)
        _print_native_preflight(console, result, outcome)
    else:
        assert isinstance(result, EvaluationTransactionResult)
        console.print("Evidence created", style="bold")
        console.print(
            f"Recorded policy result: {result.policy_verdict or 'unavailable'}"
        )
        console.print("Recipient verification: not performed")
        console.print(
            f"Evidence: {terminal_value(result.evidence_path)}",
            soft_wrap=True,
        )
        show_command(console, "report", Path(result.evidence_path))
        console.print("Next: verify with independently approved trust inputs.")

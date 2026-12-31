"""Estimate the best possible opening concurrency from rendered token counts."""

from bisect import bisect_right
from heapq import nsmallest
from itertools import accumulate

from .contracts import Doc, require


def opening_capacity(counts: list[int], model: Doc, frame_limit: int) -> Doc:
    """Bound initial admission for a validated model, without reordering its queue."""
    require(type(frame_limit) is int and frame_limit >= 0, "invalid frame limit")
    require(
        all(type(n) is int and n > 0 for n in counts),
        "invalid opening token count",
    )
    width = model["batch_size"]
    # Keep full-width demand visible even when transport limits admission.
    shortest = nsmallest(width, counts)
    reservations = list(accumulate(n + model["output"] for n in shortest))
    fitting = bisect_right(reservations, model["batch_tokens"])
    return {
        "max_opening_concurrency": min(fitting, frame_limit),
        "shortest_opening_tokens_at_cap": reservations[-1]
        if len(shortest) == width
        else None,
    }

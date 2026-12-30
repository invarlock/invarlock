"""Local authoring aid for finding controls in aligned functional results."""

from typing import Any

from .contracts import Doc, digest, encode, require


def _check_types(value: Any) -> None:
    # The JSON encoder would silently turn tuples into lists and numeric
    # object keys into strings. Neither conversion preserves input identity.
    if type(value) is dict:
        for key, item in value.items():
            require(type(key) is str, "probe object keys must be strings")
            _check_types(item)
    elif type(value) is list:
        for item in value:
            _check_types(item)
    else:
        require(
            value is None or type(value) in (bool, int, float, str),
            "probe values must be plain JSON",
        )


def select_probes(
    inputs: list[Any],
    expected: list[Any],
    observed: list[Any],
    *,
    references: list[list[Any]] | None = None,
    allow_null: bool = False,
) -> Doc:
    """Return ordered vector commitments and zero-based indices for authors.

    Supply complete, aligned JSON lists in the same input order. Each optional
    reference vector must reproduce the expected results. The caller establishes
    alignment and reference independence. Set allow_null only when top-level
    null entries are known data, never placeholders for missing observations.

    An empty index list means no such example was found. Keep the selection
    private. A vector difference neither grades an answer nor shows that a
    separately executed single input will reproduce the difference.
    """
    require(type(inputs) is list and inputs, "nonempty probe input list required")
    require(type(allow_null) is bool, "allow_null must be a boolean")
    count = len(inputs)

    def commit(values: list[Any]) -> str:
        require(
            type(values) is list and len(values) == count,
            "probe vectors must be lists of equal length",
        )
        require(
            allow_null or all(item is not None for item in values),
            "missing probe value",
        )
        try:
            _check_types(values)
            return digest(values)
        except RecursionError:
            raise ValueError("cyclic or deeply nested probe value") from None

    input_id = commit(inputs)
    require(len(set(map(digest, inputs))) == count, "duplicate probe input")
    expected_id = commit(expected)
    observed_id = commit(observed)
    reference_ids = None
    if references is not None:
        require(type(references) is list and references, "empty or invalid references")
        reference_ids = [commit(vector) for vector in references]
        require(
            all(ref == expected_id for ref in reference_ids),
            "probe reference contradicts expected results",
        )

    agreeing: list[int] = []
    distinguishing: list[int] = []
    for index, (target, actual) in enumerate(zip(expected, observed, strict=True)):
        if encode(target) == encode(actual):
            agreeing.append(index)
        else:
            distinguishing.append(index)
    return {
        "count": count,
        "inputs": input_id,
        "expected": expected_id,
        "observed": observed_id,
        "references": reference_ids,
        "agreeing": agreeing,
        "distinguishing": distinguishing,
    }

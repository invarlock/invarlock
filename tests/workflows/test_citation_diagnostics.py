"""Distinguish exact missing citation markers without inferring support."""

from invarlock.workflows.contracts import Doc
from invarlock.workflows.diagnostics import _issues
from invarlock.workflows.grading import grade


def test_required_citation_diagnostics():
    rule = {
        "kind": "text",
        "sources": ["Log-7", "Memo", "Note"],
        "required": ["East", "[Log-7]", "[Memo]"],
        "forbidden": [],
        "max_words": 40,
    }
    missing = ["missing_required", "required_citation_missing"]
    for answer, expected in (
        ("East [Log-7]", missing),
        ("East [Memo] [Memo]", missing),
        ("East [Memo] [log-7]", [*missing, "citation_membership"]),
        ("East [Memo", [*missing, "citation_missing"]),
        ("[Memo] [Log-7]", ["missing_required"]),
        ("East [Log-7] [Memo] [elsewhere]", ["citation_membership"]),
        ("East [Memo] [Log-7]", []),
        ("[Memo] No returns. East delivered five [Log-7].", []),
    ):
        session = {"answer": answer, "invalid": False}
        detail: Doc = {"status": "answer"}
        detail["mechanical"] = grade(rule, answer, session, details=detail)
        assert detail["mechanical"] == int(not expected)
        assert _issues(rule, detail, session, {}) == expected

    # Literal phrases, optional sources and absent answers have different meanings.
    rule["required"] = ["East [Log-7]"]
    assert _issues(
        rule,
        {"status": "answer", "mechanical": 0},
        {"answer": "East [Memo]", "invalid": False},
        {},
    ) == ["missing_required"]
    assert _issues(
        rule,
        {"status": "timeout", "mechanical": None},
        {"answer": None, "invalid": False},
        {},
    ) == ["timeout"]

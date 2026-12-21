from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests._support_repository_contracts import MakefileContract


def _first_party_schema_paths(root: Path) -> list[Path]:
    return [
        *sorted((root / "contracts").glob("*.json")),
        *sorted((root / "examples").rglob("*.schema.json")),
    ]


def test_public_schema_ids_use_the_canonical_contract_namespace() -> None:
    root = Path(__file__).resolve().parents[2]
    schemas = sorted((root / "contracts").glob("*.schema.json"))
    assert schemas
    for path in schemas:
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["$id"] == f"https://invarlock.dev/contracts/{path.name}"


def test_printable_identifier_patterns_reject_a_final_control_character() -> None:
    root = Path(__file__).resolve().parents[2]
    checked = 0

    def visit(value: object) -> None:
        nonlocal checked
        if isinstance(value, dict):
            pattern = value.get("pattern")
            if isinstance(pattern, str) and r"\x00-\x1f\x7f" in pattern:
                checked += 1
                assert re.search(pattern, "identifier\n") is None
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in _first_party_schema_paths(root):
        visit(json.loads(path.read_text(encoding="utf-8")))
    assert checked > 0


def test_anchored_contract_patterns_require_the_true_end_of_string() -> None:
    root = Path(__file__).resolve().parents[2]
    checked = 0

    def visit(value: object, path: Path) -> None:
        nonlocal checked
        if isinstance(value, dict):
            pattern = value.get("pattern")
            if isinstance(pattern, str) and pattern.startswith("^"):
                checked += 1
                assert not pattern.endswith("$"), (
                    f"{path} uses a terminal $ anchor that accepts a final newline"
                )
                assert pattern.endswith(r"(?![\s\S])"), (
                    f"{path} does not require the true end of the string"
                )
            for child in value.values():
                visit(child, path)
        elif isinstance(value, list):
            for child in value:
                visit(child, path)

    for path in _first_party_schema_paths(root):
        visit(json.loads(path.read_text(encoding="utf-8")), path)
    assert checked > 0


def test_make_target_parser_keeps_repeated_declarations_and_recipe_colons() -> None:
    makefile = MakefileContract(
        "verify: WORKERS = 2\n"
        "verify: test lint  ## Run checks\n"
        "\tpython -c 'print(\"result: ok\")'\n"
        "verify-fast: test\n"
        "\tpytest -q\n"
    )

    target = makefile.target("verify")

    assert target.declarations == (
        "verify: WORKERS = 2",
        "verify: test lint  ## Run checks",
    )
    assert target.prerequisites == ("test", "lint")
    assert "result: ok" in target.text
    assert "verify-fast" not in target.text


def test_make_target_parser_matches_complete_target_names() -> None:
    makefile = MakefileContract("coverage-fast:\n\ttrue\ncoverage:\n\tpytest\n")

    assert "pytest" in makefile.target("coverage").text
    assert "coverage-fast" not in makefile.target("coverage").text


def test_make_target_parser_rejects_an_absent_target() -> None:
    with pytest.raises(AssertionError, match="Make target 'missing' not found"):
        MakefileContract("test:\n\tpytest\n").target("missing")


def test_coverage_checks_untracked_runtime_files_without_requiring_staging(
    tmp_path, monkeypatch
):
    from scripts.ci.coverage_files import sources

    root = Path(__file__).resolve().parents[2]
    makefile = MakefileContract((root / "Makefile").read_text())
    collection = makefile.target("coverage").text
    recipe = makefile.target("coverage-check-files").text
    assert "--cov-fail-under=95" in collection
    assert "$(MAKE) coverage-core-report" in collection
    assert (
        "$(MAKE) coverage-check-files" in makefile.target("coverage-core-report").text
    )
    assert "--fail-under=95" in recipe
    assert "git ls-files" not in recipe
    assert "--group=core" in recipe
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "src/invarlock"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    (source / "existing.py").write_text("pass\n")
    (source / "new_untracked.py").write_text("pass\n")
    assert [path.as_posix() for path in sources("core")] == [
        "src/invarlock/existing.py",
        "src/invarlock/new_untracked.py",
    ]


@pytest.mark.parametrize("kind", ["inspect", "batch", "scalar"])
def test_semantics_checks_use_the_current_qualification_environments(
    kind, tmp_path, monkeypatch
):
    import os

    root = Path(__file__).resolve().parents[2]
    example = root / "examples/evaluator-qualification"
    maintained = example / "maintained"
    launcher = tmp_path / "uv"
    launcher.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    launcher.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    result = subprocess.run(
        ["make", "--silent", f"evaluator-{kind}-semantics", "PYTHON=true"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    calls = [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("[")
    ]
    if kind == "inspect":
        definitions = [json.loads((maintained / "inspect-profile.json").read_bytes())]
    else:
        definitions = json.loads((maintained / f"{kind}-profiles.json").read_bytes())[
            "profiles"
        ]
    expected = {
        item["historical_profile"]: example / item["lock"]
        for item in definitions
        if item["upstream"]["ecosystem"] == "pypi"
    }
    observed = {}
    for args in calls:
        provider = (
            "inspect-ai" if kind == "inspect" else args[args.index("--provider") + 1]
        )
        assert provider not in observed
        assert "--isolated" in args
        observed[provider] = root / args[args.index("--with-requirements") + 1]
    assert observed == expected
    for name, pin in {
        "inspect-ai": "agent-client-protocol==0.12.1",
        "evidently": "pandas==3.0.6",
    }.items():
        if name in observed:
            original = example / "locks" / f"{name}.txt"
            assert observed[name].read_text().splitlines() == [
                original.read_text().strip(),
                pin,
            ]

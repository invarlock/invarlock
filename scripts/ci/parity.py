"""Select locked test tools and verify disjoint installed-recipient journeys."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "examples/evaluator-qualification/matrix.json"
PARTS = 4
SCORERS = ("exact_match", "normalized_nll", "judge")
ROUTES = ("envelope", "native-json")
# The recipient and CLI come from the release-install lock. Only the build
# and pytest tools need extra pins from the matching development lock.
TOOLS = {
    "build",
    "execnet",
    "iniconfig",
    "packaging",
    "pluggy",
    "pyproject-hooks",
    "pytest",
    "pytest-xdist",
    "setuptools",
    "wheel",
}


def cases(part: int | None = None, *, catalog: Path = CATALOG) -> list[str]:
    profiles = [p["profile_id"] for p in json.loads(catalog.read_text())["profiles"]]
    if len(profiles) != 19 or len(set(profiles)) != 19:
        raise ValueError("Installed parity requires 19 distinct evaluator profiles")
    names = [
        f"test_installed_sdk_free_recipient_signed_journey[{scorer}-{profile}-{route}]"
        for scorer in SCORERS
        for route in ROUTES
        for profile in profiles
    ]
    # Supplied Langfuse captures exercise the separate file import path.
    names.extend(
        f"test_installed_supplied_native_captures[{scorer}-{route}]"
        for scorer in SCORERS
        for route in ROUTES
    )
    # Interleave profiles within each scorer and route to spread expensive cases.
    return names if part is None else names[part - 1 :: PARTS]


def _tools(lock: Path, names: set[str]) -> str:
    entries = {}
    for block in re.split(r"(?m)(?=^\S)", lock.read_text()):
        name = block.partition("==")[0]
        if name in names:
            if name in entries or "--hash=sha256:" not in block:
                raise ValueError(f"Invalid tools pin for {name}")
            entries[name] = block
    if entries.keys() != names:
        raise ValueError(f"Missing tools pins: {sorted(names - entries.keys())}")
    return "".join(entries.values())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=range(1, PARTS + 1))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--tools", type=Path)
    action.add_argument("--suite-tools", type=Path)
    action.add_argument("--test", type=Path)
    action.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.tools or args.suite_tools:
        # Offline collection exercises the real AnyIO deadline around fake
        # providers. The installed recipient stays independent of this runtime.
        names = TOOLS
        if args.suite_tools:
            names = TOOLS | {"anyio", "coverage", "idna", "pillow", "pytest-cov"}
        print(_tools(args.tools or args.suite_tools, names), end="")
        return
    expected = cases(args.part)
    if args.test:
        for name in expected:
            print(f"{args.test}::{name}")
        return
    results = list(ElementTree.parse(args.check).iter("testcase"))
    actual = [case.attrib["name"] for case in results]
    if sorted(actual) != sorted(expected) or any(
        case.find(tag) is not None
        for case in results
        for tag in ("skipped", "error", "failure")
    ):
        raise ValueError("Installed parity did not pass the exact expected cases")
    print(f"Installed parity confirmed {len(actual)} independent journeys.")


if __name__ == "__main__":
    main()

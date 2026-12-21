"""Derive release metadata from the checkout and verify wheel and sdist declarations."""

from __future__ import annotations

import configparser
import re
import tomllib
from dataclasses import dataclass
from email import policy
from email.message import Message
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from packaging.markers import InvalidMarker, Marker
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name

MAX_METADATA_BYTES = 1_048_576
RequirementIdentity = tuple[str, tuple[str, ...], str, str, str]


class ReleasePreflightError(RuntimeError):
    """Raised when a candidate fails a release preflight invariant."""


class CaseSensitiveConfigParser(configparser.ConfigParser):
    def optionxform(self, optionstr: str) -> str:
        return optionstr


@dataclass(frozen=True)
class ExpectedPackageMetadata:
    """Install-relevant metadata derived from one exact pyproject.toml."""

    name: str
    version: str
    requires_python: str | None
    requires_dist: tuple[RequirementIdentity, ...]
    provides_extra: tuple[str, ...]
    description_content_type: str | None = None
    description_body: str | None = None


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ReleasePreflightError(f"{label} must be a regular file")


def safe_archive_member_name(name: str) -> bool:
    member = PurePosixPath(name)
    return (
        bool(name)
        and not member.is_absolute()
        and "\\" not in name
        and all(part not in {"", ".", ".."} for part in member.parts)
    )


def validate_package_metadata(
    raw: bytes,
    *,
    label: str,
    expected: ExpectedPackageMetadata,
) -> None:
    if len(raw) > MAX_METADATA_BYTES:
        raise ReleasePreflightError(f"{label} metadata is too large")
    message = BytesParser(policy=policy.default).parsebytes(raw)
    if message.defects:
        raise ReleasePreflightError(f"{label} metadata is malformed")
    names = message.get_all("Name", [])
    versions = message.get_all("Version", [])
    if (
        len(names) != 1
        or re.sub(r"[-_.]+", "-", str(names[0])).casefold()
        != re.sub(r"[-_.]+", "-", expected.name).casefold()
    ):
        raise ReleasePreflightError(
            f"{label} metadata package name does not match {expected.name}"
        )
    if len(versions) != 1 or str(versions[0]) != expected.version:
        raise ReleasePreflightError(
            f"{label} metadata version does not match expected version"
        )
    _validate_package_dependencies(message, label=label, expected=expected)
    _validate_package_description(message, label=label, expected=expected)


def _validate_package_dependencies(
    message: Message, *, label: str, expected: ExpectedPackageMetadata
) -> None:
    requires_python = message.get_all("Requires-Python", [])
    if expected.requires_python is None:
        matches_python = not requires_python
    else:
        matches_python = (
            len(requires_python) == 1
            and _canonical_specifier(
                str(requires_python[0]), label=f"{label} Requires-Python"
            )
            == expected.requires_python
        )
    if not matches_python:
        raise ReleasePreflightError(
            f"{label} metadata Requires-Python does not match checkout"
        )
    observed_requirements = tuple(
        sorted(
            _requirement_identity(str(value), label=f"{label} Requires-Dist")
            for value in message.get_all("Requires-Dist", [])
        )
    )
    if observed_requirements != expected.requires_dist:
        raise ReleasePreflightError(
            f"{label} metadata Requires-Dist does not match checkout"
        )
    observed_extras = tuple(
        sorted(
            _canonical_extra(str(value), label=f"{label} Provides-Extra")
            for value in message.get_all("Provides-Extra", [])
        )
    )
    if observed_extras != expected.provides_extra:
        raise ReleasePreflightError(
            f"{label} metadata Provides-Extra does not match checkout"
        )


def _validate_package_description(
    message: Message, *, label: str, expected: ExpectedPackageMetadata
) -> None:
    if expected.description_content_type is not None:
        content_types = message.get_all("Description-Content-Type", [])
        if (
            len(content_types) != 1
            or str(content_types[0]) != expected.description_content_type
        ):
            raise ReleasePreflightError(
                f"{label} metadata Description-Content-Type does not match checkout"
            )
    if expected.description_body is None:
        return
    # Core metadata is UTF-8, even when the email parser defaults to ASCII.
    payload = message.get_payload(decode=True)
    try:
        if not isinstance(payload, bytes):
            raise ValueError("description is not a text payload")
        description = payload.decode("utf-8")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReleasePreflightError(
            f"{label} metadata README body is malformed"
        ) from exc
    if normalize_description(description) != normalize_description(
        expected.description_body
    ):
        raise ReleasePreflightError(
            f"{label} metadata README body does not match checkout"
        )


def normalize_description(value: str) -> str:
    # Archive writers may use CRLF and add a final newline. Preserve all other
    # whitespace, including Markdown's meaningful trailing spaces/blank lines.
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    return value + "\n" if value and not value.endswith("\n") else value


def _expected_readme(
    project_root: Path, project: dict[str, object]
) -> tuple[str | None, str | None]:
    readme = project.get("readme")
    if readme is None:
        return None, None
    filename: object
    if isinstance(readme, str):
        filename = readme
        content_type = {
            ".md": "text/markdown",
            ".rst": "text/x-rst",
        }.get(Path(filename).suffix.lower())
        text = None
    elif isinstance(readme, dict):
        filename = readme.get("file")
        text = readme.get("text")
        content_type = readme.get("content-type")
        if (filename is None) == (text is None):
            raise ReleasePreflightError("checkout project readme is invalid")
    else:
        raise ReleasePreflightError("checkout project readme is invalid")
    if not isinstance(content_type, str) or not content_type.strip():
        raise ReleasePreflightError("checkout readme content type is invalid")
    if filename is not None:
        if not isinstance(filename, str) or not safe_archive_member_name(filename):
            raise ReleasePreflightError("checkout readme file is invalid")
        path = project_root / filename
        if not is_within(path, project_root):
            raise ReleasePreflightError("checkout readme file is outside the project")
        require_regular_file(path, "checkout readme")
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ReleasePreflightError("checkout readme is unreadable") from exc
    if not isinstance(text, str):
        raise ReleasePreflightError("checkout readme text is invalid")
    return content_type, text


def _canonical_specifier(value: str, *, label: str) -> str:
    try:
        return str(SpecifierSet(value))
    except InvalidSpecifier as exc:
        raise ReleasePreflightError(f"{label} is invalid") from exc


def _canonical_extra(value: str, *, label: str) -> str:
    if not value or value != value.strip():
        raise ReleasePreflightError(f"{label} is invalid")
    normalized = str(canonicalize_name(value))
    if not normalized:
        raise ReleasePreflightError(f"{label} is invalid")
    return normalized


def _requirement_identity(
    value: str, *, label: str, extra: str | None = None
) -> RequirementIdentity:
    try:
        requirement = Requirement(value)
        marker = requirement.marker
        if extra is not None:
            extra_marker = f'extra == "{extra}"'
            marker = Marker(
                extra_marker if marker is None else f"({marker}) and {extra_marker}"
            )
    except (InvalidMarker, InvalidRequirement) as exc:
        raise ReleasePreflightError(f"{label} is invalid") from exc
    return (
        str(canonicalize_name(requirement.name)),
        tuple(sorted(str(canonicalize_name(item)) for item in requirement.extras)),
        str(requirement.specifier),
        requirement.url or "",
        str(marker) if marker is not None else "",
    )


def _project_table(project_root: Path) -> dict[str, object]:
    pyproject = project_root / "pyproject.toml"
    require_regular_file(pyproject, "checkout pyproject.toml")
    try:
        payload = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = payload["project"]
    except (KeyError, OSError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise ReleasePreflightError("checkout project metadata is unreadable") from exc
    if not isinstance(project, dict):
        raise ReleasePreflightError("checkout project metadata is unreadable")
    return project


def expected_package_metadata(project_root: Path) -> ExpectedPackageMetadata:
    project = _project_table(project_root)
    name = project.get("name")
    version = project.get("version")
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(version, str)
        or not version
    ):
        raise ReleasePreflightError("checkout project identity is invalid")
    requires_python_value = project.get("requires-python")
    if requires_python_value is not None and not isinstance(requires_python_value, str):
        raise ReleasePreflightError("checkout requires-python is invalid")
    requires_python = (
        _canonical_specifier(
            requires_python_value, label="checkout project requires-python"
        )
        if requires_python_value is not None
        else None
    )
    dependencies = project.get("dependencies", [])
    if not isinstance(dependencies, list) or any(
        not isinstance(value, str) for value in dependencies
    ):
        raise ReleasePreflightError("checkout project dependencies are invalid")
    requirements = [
        _requirement_identity(value, label="checkout project dependency")
        for value in dependencies
    ]
    optional = project.get("optional-dependencies", {})
    if not isinstance(optional, dict):
        raise ReleasePreflightError(
            "checkout project optional dependencies are invalid"
        )
    extras: list[str] = []
    for extra_name, values in optional.items():
        if not isinstance(extra_name, str):
            raise ReleasePreflightError(
                "checkout project optional dependency name is invalid"
            )
        extra = _canonical_extra(
            extra_name, label="checkout project optional dependency name"
        )
        if extra in extras:
            raise ReleasePreflightError(
                "checkout project optional dependency names are ambiguous"
            )
        if not isinstance(values, list) or any(
            not isinstance(value, str) for value in values
        ):
            raise ReleasePreflightError(
                "checkout project optional dependencies are invalid"
            )
        extras.append(extra)
        requirements.extend(
            _requirement_identity(
                value,
                label="checkout project optional dependency",
                extra=extra,
            )
            for value in values
        )
    description_content_type, description_body = _expected_readme(project_root, project)
    return ExpectedPackageMetadata(
        name=name,
        version=version,
        requires_python=requires_python,
        requires_dist=tuple(sorted(requirements)),
        provides_extra=tuple(sorted(extras)),
        description_content_type=description_content_type,
        description_body=description_body,
    )


def _entry_point_group(value: object, *, label: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ReleasePreflightError(f"{label} entry points must be a table")
    entries: dict[str, str] = {}
    for name, target in value.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(target, str)
            or not target.strip()
        ):
            raise ReleasePreflightError(f"{label} entry point is invalid")
        entries[name] = target.strip()
    return entries


def read_distribution_project(project_root: Path) -> tuple[str, str]:
    """Read one first-party distribution name and version from its checkout."""

    metadata = expected_package_metadata(project_root)
    return metadata.name, metadata.version


def expected_entry_points(repo_root: Path) -> dict[str, dict[str, str]]:
    pyproject = repo_root / "pyproject.toml"
    require_regular_file(pyproject, "checkout pyproject.toml")
    try:
        payload = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ReleasePreflightError("checkout pyproject.toml is unreadable") from exc
    project = payload.get("project")
    if not isinstance(project, dict):
        raise ReleasePreflightError("checkout pyproject.toml has no project table")
    expected: dict[str, dict[str, str]] = {}
    for project_key, group_name in (
        ("scripts", "console_scripts"),
        ("gui-scripts", "gui_scripts"),
    ):
        if project_key in project:
            group = _entry_point_group(
                project[project_key], label=f"project.{project_key}"
            )
            if group:
                expected[group_name] = group
    if "entry-points" in project:
        custom_groups = project["entry-points"]
        if not isinstance(custom_groups, dict):
            raise ReleasePreflightError("project.entry-points must be a table")
        for group_name, entries in custom_groups.items():
            if not isinstance(group_name, str) or not group_name.strip():
                raise ReleasePreflightError("project entry-point group is invalid")
            group = _entry_point_group(
                entries, label=f"project.entry-points.{group_name}"
            )
            if group:
                expected[group_name] = group
    return expected


def _parse_entry_points(raw: bytes, *, label: str) -> dict[str, dict[str, str]]:
    if len(raw) > MAX_METADATA_BYTES:
        raise ReleasePreflightError(f"{label} entry points are too large")
    parser = CaseSensitiveConfigParser(interpolation=None, strict=True)
    try:
        parser.read_string(raw.decode("utf-8"))
    except (UnicodeDecodeError, configparser.Error) as exc:
        raise ReleasePreflightError(f"{label} entry points are unreadable") from exc
    if parser.defaults():
        raise ReleasePreflightError(f"{label} entry points must not use defaults")
    entries: dict[str, dict[str, str]] = {}
    for group_name in parser.sections():
        group: dict[str, str] = {}
        for name, target in parser.items(group_name, raw=True):
            if not name.strip() or not target.strip() or name in group:
                raise ReleasePreflightError(f"{label} entry point is invalid")
            group[name] = target.strip()
        entries[group_name] = group
    return entries


def validate_entry_points(
    raw: bytes | None,
    *,
    expected: dict[str, dict[str, str]],
    label: str,
) -> None:
    observed = _parse_entry_points(raw, label=label) if raw is not None else {}
    if observed != expected:
        raise ReleasePreflightError(f"{label} entry points do not match checkout")

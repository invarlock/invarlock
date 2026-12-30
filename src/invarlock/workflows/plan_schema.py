"""Prepare single-resource workflow schema checks without caching plan values."""

import re
from collections.abc import Iterator
from typing import Any, cast

from jsonschema import Draft202012Validator, ValidationError, validators
from jsonschema.protocols import Validator

from invarlock.core.runtime_provider.offline_profile import PlanValidator


def _possible(branch: Any, value: dict[str, Any]) -> bool:
    if not isinstance(branch, dict):
        return True
    for required in branch.get("required", ()):
        if required not in value:
            return False
    for name in ("kind", "type"):
        tag = value.get(name)
        prop = branch.get("properties", {}).get(name)
        if type(tag) is str and isinstance(prop, dict):
            if "const" in prop and tag != prop["const"]:
                return False
            if "enum" in prop and tag not in prop["enum"]:
                return False
    return True


def _children(root: Validator, targets: dict[str, Validator]) -> dict[int, Validator]:
    # All keys belong to this schema and remain live for its lifetime. Only
    # prepare validators, never plan values or validation results.
    prepared: dict[int, Validator] = {}

    def prepare(branch: Any) -> None:
        if not isinstance(branch, dict) or id(branch) in prepared:
            return
        if len(branch) == 1 and "$ref" in branch:
            prepared[id(branch)] = targets[branch["$ref"]]
            return
        prepared[id(branch)] = root.evolve(schema=branch)
        for child in branch.get("properties", {}).values():
            prepare(child)
        prepare(branch.get("items"))
        prepare(branch.get("additionalProperties"))
        for child in branch.get("oneOf", ()):
            prepare(child)

    prepare(root.schema)
    for target in targets.values():
        prepare(target.schema)
    return prepared


def _valid_extras(
    prepared: dict[int, Validator], branch: Any, instance: Any, parent: dict[str, Any]
) -> bool:
    if type(instance) is not dict or "patternProperties" in parent:
        return False
    if not instance or branch is True:
        return True
    names = parent.get("properties")
    if names:
        return bool(instance.keys() <= names.keys())
    child = prepared.get(id(branch))
    return child is not None and all(map(child.is_valid, instance.values()))


def plan_validator(schema: dict[str, Any]) -> Validator:
    """Prepare repeated child checks within a single-resource schema."""
    refs = {
        f"#/$defs/{name}": branch
        for name, branch in schema.get("$defs", {}).items()
        if re.fullmatch(r"[A-Za-z0-9_-]+", name)
    }

    def local(node: Any) -> bool:
        if isinstance(node, list):
            return all(map(local, node))
        if not isinstance(node, dict):
            return True
        for key, child in node.items():
            if key == "$ref":
                if child not in refs:
                    return False
            elif key.startswith("$") and key != "$defs":
                if node is not schema or key not in ("$schema", "$id"):
                    return False
            elif not local(child):
                return False
        return True

    draft = Draft202012Validator.META_SCHEMA["$id"]
    if schema.get("$schema", draft) != draft or not local(schema):
        return cast(Validator, PlanValidator(schema))

    stock = PlanValidator.VALIDATORS

    def properties(
        validator: Validator,
        fields: dict[str, Any],
        instance: Any,
        parent: dict[str, Any],
    ) -> Iterator[ValidationError]:
        if type(instance) is not dict:
            yield from stock["properties"](validator, fields, instance, parent)
            return
        for name, branch in fields.items():
            if name in instance:
                child = prepared.get(id(branch))
                if child is None:  # Delegate boolean and unprepared schemas.
                    yield from stock["properties"](
                        validator, {name: branch}, instance, parent
                    )
                    continue
                for error in child.iter_errors(instance[name]):
                    error.path.appendleft(name)
                    error.schema_path.appendleft(name)
                    yield error

    def items(
        validator: Validator, branch: Any, instance: Any, parent: dict[str, Any]
    ) -> Iterator[ValidationError]:
        child = prepared.get(id(branch))
        if type(instance) is not list or child is None:
            yield from stock["items"](validator, branch, instance, parent)
            return
        for index in range(len(parent.get("prefixItems", ())), len(instance)):
            for error in child.iter_errors(instance[index]):
                error.path.appendleft(index)
                yield error

    def additional_properties(
        validator: Validator, branch: Any, instance: Any, parent: dict[str, Any]
    ) -> Iterator[ValidationError]:
        if _valid_extras(prepared, branch, instance, parent):
            return
        # Let the stock validator order and locate all failing properties.
        yield from stock["additionalProperties"](validator, branch, instance, parent)

    exact = {
        "string": str,
        "object": dict,
        "array": list,
        "integer": int,
        "boolean": bool,
        "null": type(None),
    }

    def check_type(
        validator: Validator, types: Any, instance: Any, parent: dict[str, Any]
    ) -> Iterator[ValidationError]:
        # Only exact builtins. Strict integers exclude both bool and float.
        if type(types) is str and type(instance) is exact.get(types):
            return
        yield from stock["type"](validator, types, instance, parent)

    def one_of(
        validator: Validator, choices: list[Any], instance: Any, parent: dict[str, Any]
    ) -> Iterator[ValidationError]:
        if type(instance) is dict:
            possible = [
                choice
                for choice in choices
                if _possible(
                    refs[choice["$ref"]]
                    if isinstance(choice, dict) and set(choice) == {"$ref"}
                    else choice,
                    instance,
                )
            ]
            if len(possible) == 1:
                child = prepared.get(id(possible[0]))
                if child is not None and child.is_valid(instance):
                    return
        # Preserve complete branch diagnostics and ambiguity detection on failure.
        yield from stock["oneOf"](validator, choices, instance, parent)

    def check_ref(
        _validator: Validator, ref: str, instance: Any, _parent: dict[str, Any]
    ) -> Iterator[ValidationError]:
        # local() excludes nested scopes and nontrivial pointers. Only prepare
        # the schema. Every occurrence still validates its own value and siblings.
        yield from targets[ref].iter_errors(instance)

    result = validators.extend(
        PlanValidator,
        {
            "oneOf": one_of,
            "additionalProperties": additional_properties,
            "$ref": check_ref,
            "items": items,
            "properties": properties,
            "type": check_type,
        },
    )(schema)
    targets = {ref: result.evolve(schema=branch) for ref, branch in refs.items()}
    prepared = _children(result, targets)
    return cast(Validator, result)

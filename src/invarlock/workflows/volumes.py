"""Physical page placement for one signed, independently approved review."""

from pathlib import Path

from .contracts import PAGE_LIMIT, TOTAL_LIMIT, Doc, digest, fields, require

FORMAT = "invarlock/workflow-volumes-v1"


def capacity(plan: Doc) -> int:
    return int(plan["packaging"]["total_bytes"]) if "packaging" in plan else TOTAL_LIMIT


def page_limit(plan: Doc) -> int:
    # Reserve room for a second page when the operator selects small volumes.
    return (
        min(PAGE_LIMIT, int(plan["packaging"]["volume_bytes"]) // 2)
        if "packaging" in plan
        else PAGE_LIMIT
    )


def partition(plan: Doc, shards: list[Doc]) -> list[Doc]:
    """Canonical next-fit order. No partition can change scheduling or policy."""
    options = plan["packaging"]
    volumes: list[Doc] = []
    seen: set[str] = set()
    total = 0
    for item in shards:
        fields(item, "name sha256 bytes")
        size = item["bytes"]
        name = item["name"]
        require(
            type(size) is int
            and 0 < size <= page_limit(plan)
            and isinstance(name, str)
            and name not in seen,
            "invalid or duplicate volume page",
        )
        # Names are never used as paths from the incoming index. Only the
        # separately derived job schedule opens files.
        seen.add(name)
        if not volumes or volumes[-1]["bytes"] + size > options["volume_bytes"]:
            require(len(volumes) < options["max_volumes"], "too many evidence volumes")
            volumes.append(
                {"name": f"volume-{len(volumes):04d}", "bytes": 0, "shards": []}
            )
        volumes[-1]["shards"].append(item)
        volumes[-1]["bytes"] += size
        total += size
        require(total <= capacity(plan), "aggregate volume limit exceeded")
    return volumes


def locations(volumes: list[Doc]) -> dict[str, str]:
    return {
        item["name"]: volume["name"] for volume in volumes for item in volume["shards"]
    }


def summary(volumes: list[Doc]) -> list[Doc]:
    return [
        {
            "name": v["name"],
            "bytes": v["bytes"],
            "pages": len(v["shards"]),
            "inventory": digest(v["shards"]),
        }
        for v in volumes
    ]


def inspect(root: Path, plan: Doc, declared: list[Doc]) -> dict[str, str]:
    """Authenticate layout before opening any member of a potentially large set."""
    from .contracts import encode

    require(
        isinstance(declared, list)
        and 0 < len(declared) <= plan["packaging"]["max_volumes"],
        "missing or extra volumes",
    )
    for v in declared:
        fields(v, "name bytes shards")
        require(isinstance(v["shards"], list) and v["shards"], "empty volume")
    expected = partition(plan, [s for v in declared for s in v["shards"]])
    require(
        encode(expected) == encode(declared), "unexpected volume order or membership"
    )
    remaining = {"plan.json", "workflow.json", *(v["name"] for v in expected)}
    total = 0
    for path in root.iterdir():
        require(
            not path.is_symlink() and path.name in remaining,
            "unexpected review component",
        )
        remaining.remove(path.name)
        if path.name.endswith(".json"):
            require(path.is_file(), "invalid volume header")
            total += path.stat().st_size
    require(not remaining, "missing review component")
    for v in expected:
        directory = root / v["name"]
        require(
            directory.is_dir() and not directory.is_symlink(),
            "invalid volume directory",
        )
        sizes = {s["name"]: s["bytes"] for s in v["shards"]}
        for page in directory.iterdir():
            require(
                not page.is_symlink()
                and page.is_file()
                and page.name in sizes
                and page.stat().st_size == sizes.pop(page.name),
                "unexpected, substituted or oversized volume page",
            )
        require(not sizes, "missing volume page")
        total += v["bytes"]
    require(total <= capacity(plan), "aggregate review exceeds capacity")
    return locations(expected)

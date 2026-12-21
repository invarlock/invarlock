"""Strict Linux route checks for native runtime entry points."""

from pathlib import Path


def require_loopback_routes(
    ipv4_route_path: Path,
    ipv6_route_path: Path,
    *,
    label: str,
    error: type[Exception],
) -> None:
    """Read both tables and validate all rows before deciding isolation."""

    try:
        ipv4 = ipv4_route_path.read_text(encoding="ascii", errors="strict").splitlines()
        ipv6 = ipv6_route_path.read_text(encoding="ascii", errors="strict").splitlines()
    except (OSError, UnicodeError) as exc:
        raise error(f"{label} cannot verify the network namespace") from exc

    if not ipv4 or ipv4[0].split()[:1] != ["Iface"]:
        raise error(f"{label} cannot verify the IPv4 route table")
    interfaces: set[str] = set()
    for line in ipv4[1:]:
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 11:
            raise error(f"{label} cannot verify the IPv4 route table")
        interfaces.add(fields[0])
    for line in ipv6:
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 10:
            raise error(f"{label} cannot verify the IPv6 route table")
        interfaces.add(fields[-1])
    if interfaces - {"lo"}:
        raise error(f"{label} requires a network-disabled container")

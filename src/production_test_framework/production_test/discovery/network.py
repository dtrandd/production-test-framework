# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Decide which of a host's interfaces are frontend (management) and which backend (data plane)."""

import ipaddress
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from .parsers import HostFacts, LinkState, NetInterface

__all__ = ["BACKEND_MIN_MBPS", "Classified", "Role", "classify_interfaces", "links_down", "subnets"]

#: A physical NIC this fast, carrying no default route, is taken for a data-plane NIC.
BACKEND_MIN_MBPS = 100_000

_VIRTUAL_PREFIXES = (
    "docker", "veth", "cni", "flannel", "cali", "virbr", "kube", "tunl", "vxlan", "cilium",
    "lxc", "tailscale", "wg", "genev", "nodelocaldns", "br-", "podman", "weave", "ovs-system",
)  # fmt: skip


class Role(StrEnum):
    FRONTEND = "frontend"
    BACKEND = "backend"
    UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class Classified:
    interface: NetInterface
    role: Role
    reason: str


def _networks(cidrs: Iterable[str]) -> list[ipaddress.IPv4Network]:
    return [ipaddress.IPv4Network(cidr, strict=False) for cidr in cidrs]


def _in_any(interface: NetInterface, networks: Sequence[ipaddress.IPv4Network]) -> bool:
    ips = [ipaddress.IPv4Interface(address).ip for address in interface.addresses]
    return any(ip in network for ip in ips for network in networks)


def _relevant(interface: NetInterface) -> bool:
    """Interfaces worth listing: not loopback, not container plumbing, not a bond or bridge member."""
    if interface.link_type == "loopback" or interface.master:
        return False
    if interface.name.startswith(_VIRTUAL_PREFIXES):
        return False
    return interface.physical or bool(interface.addresses)


def _role(
    interface: NetInterface,
    facts: HostFacts,
    frontend_networks: Sequence,
    backend_networks: Sequence,
    frontend_macs: set[str],
    backend_macs: set[str],
) -> tuple[Role, str]:
    if _in_any(interface, frontend_networks):
        return Role.FRONTEND, "in a configured frontend CIDR"
    if _in_any(interface, backend_networks):
        return Role.BACKEND, "in a configured backend CIDR"
    mac = (interface.mac or "").lower()
    if mac and mac in frontend_macs:
        return Role.FRONTEND, "listed as frontend in the inventory"
    if mac and mac in backend_macs:
        return Role.BACKEND, "listed as backend in the inventory"
    if facts.carries_ssh_session(interface):
        return Role.FRONTEND, "carries the SSH session"
    if any(dev == interface.name for dev, _ in facts.default_routes):
        return Role.FRONTEND, "carries the default route"
    if interface.rdma_device or interface.link_type == "infiniband":
        return Role.BACKEND, f"RDMA device {interface.rdma_device or interface.name}"
    if interface.physical and (interface.speed_mbps or 0) >= BACKEND_MIN_MBPS:
        return Role.BACKEND, f"{interface.speed_mbps // 1000} Gb/s link"
    return Role.UNCLASSIFIED, "no rule matched; review it"


def classify_interfaces(
    facts: HostFacts,
    frontend_cidrs: Iterable[str] = (),
    backend_cidrs: Iterable[str] = (),
    frontend_macs: Iterable[str] = (),
    backend_macs: Iterable[str] = (),
) -> list[Classified]:
    """
    Each relevant interface of *facts* with its role. Configured CIDRs win, then MACs the
    inventory already assigns, then what the host shows: the SSH session or default route
    means frontend, an RDMA device or a fast physical link means backend.
    """
    frontend_networks, backend_networks = _networks(frontend_cidrs), _networks(backend_cidrs)
    known_frontend = {mac.lower() for mac in frontend_macs}
    known_backend = {mac.lower() for mac in backend_macs}
    classified = []
    for interface in facts.interfaces:
        if _relevant(interface):
            role, reason = _role(interface, facts, frontend_networks, backend_networks, known_frontend, known_backend)
            classified.append(Classified(interface, role, reason))
    return classified


def links_down(classified: Iterable[Classified]) -> list[Classified]:
    """The frontend and backend interfaces whose link is known to be down."""
    return [
        item
        for item in classified
        if item.role is not Role.UNCLASSIFIED and item.interface.link not in (None, LinkState.UP)
    ]


def subnets(classified: Iterable[Classified]) -> tuple[dict[str, str], list[str]]:
    """
    The networks the interfaces have addresses in, each with its role ("other" when the
    interfaces in it disagree or are unclassified), and a note for every disagreement.
    """
    roles: dict[str, set[str]] = {}
    for item in classified:
        for address in item.interface.addresses:
            network = str(ipaddress.ip_interface(address).network)
            roles.setdefault(network, set()).add(item.role.value)
    found: dict[str, str] = {}
    notes = []
    for network in sorted(roles, key=lambda n: ipaddress.ip_network(n)):
        seen = roles[network]
        if seen in ({"frontend"}, {"backend"}):
            found[network] = next(iter(seen))
        else:
            found[network] = "other"
            if len(seen) > 1:
                notes.append(f"subnet {network} holds interfaces classified as {', '.join(sorted(seen))}")
    return found, notes

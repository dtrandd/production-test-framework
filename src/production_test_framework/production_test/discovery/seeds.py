# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The addresses discovery probes: given hosts, inventory machines, and SSH answers in swept networks."""

import ipaddress
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from ...cluster_config import is_filled
from ...helper import check_tcp_connectivity, parallel_map

__all__ = ["MAX_SWEEP_ADDRESSES", "inventory_addresses", "ssh_target", "sweep"]

#: Anything larger is almost certainly a typo, and would take a very long time.
MAX_SWEEP_ADDRESSES = 65_536


def inventory_addresses(inventory: Mapping[str, Any] | None) -> list[str]:
    """Each inventory machine's provisioning IP, else its hostname."""
    addresses = []
    for machine in (inventory or {}).get("machines") or []:
        provisioning = (machine or {}).get("provisioning") or {}
        for key in ("ip", "hostname"):
            value = provisioning.get(key)
            if is_filled(value):
                addresses.append(str(value))
                break
    return addresses


def sweep(cidrs: Iterable[str], timeout: float = 1.0, check: Callable[..., bool] = check_tcp_connectivity) -> list[str]:
    """The addresses in *cidrs* that accept a TCP connection on the SSH port, in address order."""
    networks = [ipaddress.IPv4Network(cidr, strict=False) for cidr in cidrs]
    if (total := sum(network.num_addresses for network in networks)) > MAX_SWEEP_ADDRESSES:
        raise ValueError(f"refusing to sweep {total} addresses; split the networks to at most a /16")
    addresses = sorted({address for network in networks for address in network.hosts()})
    answered = parallel_map(lambda a: check(str(a), 22, timeout=timeout), addresses, max_workers=64)
    return [str(address) for address, ok in zip(addresses, answered, strict=True) if ok]


def ssh_target(address: str, user: str | None) -> str:
    """``user@address``, unless the address already names a user or no user is configured."""
    return f"{user}@{address}" if user and "@" not in address else address

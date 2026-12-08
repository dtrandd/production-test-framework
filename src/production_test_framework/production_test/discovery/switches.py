# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The switches the hosts are cabled to and the port each NIC is on, from host LLDP and switch MAC tables."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass

from ...cluster_config import Switch
from ...switch.mac import normalize_mac
from ...switch.network_switch import NetworkSwitch
from .parsers import HostFacts

__all__ = [
    "DiscoveredSwitch",
    "SwitchLink",
    "guess_switch_type",
    "links_from_lldp",
    "links_from_mac_tables",
]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SwitchLink:
    """Host *interface* (MAC *mac*) is cabled to *port* on switch *switch*."""

    host: str
    interface: str
    mac: str | None
    switch: str
    port: str
    source: str


@dataclass(frozen=True)
class DiscoveredSwitch:
    name: str
    mgmt_address: str | None = None
    type: str | None = None


_TYPE_HINTS = (
    ("cumulus", "nvidia-cumulus"),
    ("arista", "arista-eos"),
    (" eos", "arista-eos"),
    ("nx-os", "cisco-nxos"),
    ("nexus", "cisco-nxos"),
)


def guess_switch_type(description: str | None) -> str | None:
    """The switch driver an LLDP system description points to, or None."""
    text = f" {description or ''}".lower()
    return next((switch_type for hint, switch_type in _TYPE_HINTS if hint in text), None)


def links_from_lldp(hosts: Iterable[HostFacts]) -> tuple[list[SwitchLink], dict[str, DiscoveredSwitch]]:
    """The links every host's LLDP neighbours describe, and the switches they name."""
    links: list[SwitchLink] = []
    switches: dict[str, DiscoveredSwitch] = {}
    for facts in hosts:
        for neighbour in facts.lldp:
            name = neighbour.switch_name or neighbour.chassis_id
            if not name or not neighbour.switch_port:
                continue
            interface = facts.interface(neighbour.interface)
            links.append(
                SwitchLink(
                    facts.hostname,
                    neighbour.interface,
                    interface.mac if interface else None,
                    name,
                    neighbour.switch_port,
                    "lldp",
                )
            )
            known = switches.get(name)
            if known is None or (known.mgmt_address is None and neighbour.mgmt_address):
                switches[name] = DiscoveredSwitch(
                    name,
                    neighbour.mgmt_address,
                    guess_switch_type(neighbour.description),
                )
    return links, switches


def _host_macs(hosts: Iterable[HostFacts]) -> dict[str, tuple[str, str]]:
    return {
        normalize_mac(interface.mac): (facts.hostname, interface.name)
        for facts in hosts
        for interface in facts.interfaces
        if interface.mac and normalize_mac(interface.mac)
    }


def links_from_mac_tables(
    hosts: Sequence[HostFacts],
    credentials: Iterable[Switch],
    factory: Callable[[str, str, str, str], NetworkSwitch],
) -> tuple[list[SwitchLink], list[str]]:
    """
    Links read from the switches' MAC tables, and a note per switch that could not be read.
    A MAC learned on several ports, on one switch or several, is placed on the port with the
    fewest MACs: the edge port it is cabled to, rather than an uplink.
    """
    owners = _host_macs(hosts)
    notes: list[str] = []
    places: dict[str, tuple[int, str, str]] = {}
    for switch in credentials:
        try:
            with closing(factory(switch.type, switch.ip, switch.username, switch.password)) as client:
                entries = client.mac_table
        except Exception as exc:  # a driver failure only loses this switch's links
            _log.warning("switch %s: could not read its MAC table: %s", switch.name, exc)
            notes.append(f"switch {switch.name}: MAC table not read ({type(exc).__name__})")
            continue
        load = Counter(entry.port for entry in entries)
        for entry in entries:
            mac = normalize_mac(entry.mac)
            if mac in owners and (mac not in places or load[entry.port] < places[mac][0]):
                places[mac] = (load[entry.port], switch.name, entry.port)
    links = []
    for mac, (_, switch_name, port) in sorted(places.items()):
        host, interface = owners[mac]
        links.append(SwitchLink(host, interface, mac, switch_name, port, "mac-table"))
    return links, notes

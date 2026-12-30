# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The tables printed once discovery is over: hosts, switches, and which switch port each NIC is on."""

import re
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from ...cluster_config import PLACEHOLDER, is_filled
from .network import Role, links_down
from .switches import port_state

if TYPE_CHECKING:
    from .stage import DiscoveryResult

__all__ = ["render_summary"]


def _table(title: str, *columns: str) -> Table:
    table = Table(title=f"\n{title}")
    for column in columns:
        table.add_column(column, overflow="fold")
    return table


def _value_or_placeholder(value: object) -> str | Text:
    return str(value) if is_filled(value) else Text(PLACEHOLDER, style="yellow")


def _natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def _roles(result: DiscoveryResult) -> dict[tuple[str, str], str]:
    return {(host, item.interface.name): str(item.role) for host, items in result.classified.items() for item in items}


def _state_text(state: str | None) -> str | Text:
    if state is None:
        return Text("-", style="dim")
    return Text(str(state), style="green" if state == "up" else "red")


def _hosts_table(result: DiscoveryResult) -> Table:
    table = _table("Discovered hosts", "Host", "CPU", "Memory", "GPUs", "Frontend", "Backend", "Notes")
    for facts in result.hosts:
        classified = result.classified.get(facts.hostname, [])
        roles = [c.role for c in classified]
        down = [f"{c.interface.name} link down ({c.interface.link})" for c in links_down(classified)]
        notes = Text("; ".join(facts.warnings), style="yellow")
        if down:
            notes.append(("; " if facts.warnings else "") + "; ".join(down), style="red")
        cpu = facts.cpu
        table.add_row(
            facts.hostname,
            (f"{cpu.sockets}x {cpu.model}" if cpu.sockets else cpu.model) if cpu else "-",
            f"{facts.memory_gib:g} GiB" if facts.memory_gib else "-",
            facts.gpu_summary(),
            str(roles.count(Role.FRONTEND)),
            str(roles.count(Role.BACKEND)),
            notes,
        )
    for target, reason in result.failures.items():
        table.add_row(target, "", "", "", "", "", Text(f"not reached: {reason}", style="red"))
    return table


def _model_and_software(result: DiscoveryResult, entry: dict) -> tuple[str | Text, str | Text]:
    """From the switch's own status when it was read, else from the LLDP description the hosts saw."""
    if status := result.switch_status.get(entry.get("name")):
        software = status.software_version or "-"
        if status.firmware_version and status.firmware_version != status.software_version:
            software = f"{software} (firmware {status.firmware_version})"
        return status.model or "-", software
    lldp = result.lldp_switches.get(entry.get("name")) or next(
        (s for s in result.lldp_switches.values() if s.mgmt_address and s.mgmt_address == entry.get("ip")), None
    )
    description = (lldp.description if lldp else None) or "-"
    return Text("-", style="dim"), Text(description.partition(" running on ")[0], style="dim")


def _switches_table(result: DiscoveryResult, entries: list[dict]) -> Table:
    """The switches the inventory lists, with what discovery saw of each."""
    roles = _roles(result)
    table = _table(
        "Switches",
        "Switch", "Type", "Management IP", "Model", "Software", "Found by", "Host links", "Networks", "Credentials",
    )  # fmt: skip
    for entry in entries:
        links = [link for link in result.links if link.switch == entry.get("name")]
        networks = {roles.get((link.host, link.interface), "unclassified") for link in links}
        credentials = is_filled(entry.get("username")) and is_filled(entry.get("password"))
        table.add_row(
            str(entry.get("name")),
            _value_or_placeholder(entry.get("type")),
            _value_or_placeholder(entry.get("ip")),
            *_model_and_software(result, entry),
            ", ".join(sorted({link.source for link in links})) or "inventory",
            str(len(links)),
            ", ".join(sorted(networks)) or "-",
            Text("set", style="green") if credentials else Text(PLACEHOLDER, style="yellow"),
        )
    return table


def _topology_table(result: DiscoveryResult) -> Table:
    """Which switch port each host NIC is cabled to."""
    roles = _roles(result)
    table = _table(
        "Topology", "Switch", "Switch port", "Port state", "Host", "Host interface", "Host link", "Network", "Found by"
    )
    interfaces = {(f.hostname, i.name): i for f in result.hosts for i in f.interfaces}
    previous = None
    ordered = sorted(result.links, key=lambda link: (link.switch, _natural_key(link.port), link.host, link.interface))
    for link in ordered:
        role = roles.get((link.host, link.interface), "unclassified")
        nic = interfaces.get((link.host, link.interface))
        table.add_row(
            link.switch if link.switch != previous else "",
            link.port,
            _state_text(port_state(result.ports.get((link.switch, link.port)))),
            link.host,
            link.interface,
            _state_text(nic.link if nic else None),
            Text(role, style="dim") if role == "unclassified" else role,
            link.source,
        )
        previous = link.switch
    return table


def render_summary(result: DiscoveryResult) -> RenderableType:
    parts: list[RenderableType] = [_hosts_table(result)]
    if result.draft is None:
        return Group(*parts)
    if entries := result.draft.data.get("switches"):
        parts.append(_switches_table(result, entries))
    if result.links:
        parts.append(_topology_table(result))
    lines = [f"{name}: {path}" for name, path in result.files.items()]
    draft = result.draft
    lines.append(f"{len(draft.placeholders)} placeholder(s) and {len(draft.notes)} review note(s) in the inventory")
    parts.append(Text("\n".join(lines)))
    return Group(*parts)

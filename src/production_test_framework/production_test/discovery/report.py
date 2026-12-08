# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The tables printed once discovery is over: hosts, switches, and which switch port each NIC is on."""

import re
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from ...cluster_config import PLACEHOLDER, is_filled
from .network import Role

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


def _hosts_table(result: DiscoveryResult) -> Table:
    table = _table("Discovered hosts", "Host", "CPU", "Memory", "GPUs", "Frontend", "Backend", "Notes")
    for facts in result.hosts:
        roles = [c.role for c in result.classified.get(facts.hostname, [])]
        cpu = facts.cpu
        table.add_row(
            facts.hostname,
            (f"{cpu.sockets}x {cpu.model}" if cpu.sockets else cpu.model) if cpu else "-",
            f"{facts.memory_gib:g} GiB" if facts.memory_gib else "-",
            facts.gpu_summary(),
            str(roles.count(Role.FRONTEND)),
            str(roles.count(Role.BACKEND)),
            Text("; ".join(facts.warnings), style="yellow"),
        )
    for target, reason in result.failures.items():
        table.add_row(target, "", "", "", "", "", Text(f"not reached: {reason}", style="red"))
    return table


def _switches_table(result: DiscoveryResult, entries: list[dict]) -> Table:
    """The switches the inventory lists, with what discovery saw of each."""
    roles = _roles(result)
    table = _table("Switches", "Switch", "Type", "Management IP", "Found by", "Host links", "Networks", "Credentials")
    for entry in entries:
        links = [link for link in result.links if link.switch == entry.get("name")]
        networks = {roles.get((link.host, link.interface), "unclassified") for link in links}
        credentials = is_filled(entry.get("username")) and is_filled(entry.get("password"))
        table.add_row(
            str(entry.get("name")),
            _value_or_placeholder(entry.get("type")),
            _value_or_placeholder(entry.get("ip")),
            ", ".join(sorted({link.source for link in links})) or "inventory",
            str(len(links)),
            ", ".join(sorted(networks)) or "-",
            Text("set", style="green") if credentials else Text(PLACEHOLDER, style="yellow"),
        )
    return table


def _topology_table(result: DiscoveryResult) -> Table:
    """Which switch port each host NIC is cabled to."""
    roles = _roles(result)
    table = _table("Topology", "Switch", "Port", "Host", "Interface", "Network", "Found by")
    previous = None
    ordered = sorted(result.links, key=lambda link: (link.switch, _natural_key(link.port), link.host, link.interface))
    for link in ordered:
        role = roles.get((link.host, link.interface), "unclassified")
        table.add_row(
            link.switch if link.switch != previous else "",
            link.port,
            link.host,
            link.interface,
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

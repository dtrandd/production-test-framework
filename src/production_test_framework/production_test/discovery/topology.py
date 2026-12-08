# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Draw the host-to-switch cabling discovery found, as Graphviz DOT and as Mermaid."""

import re
from collections.abc import Iterable

from .switches import SwitchLink

__all__ = ["to_dot", "to_mermaid"]


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _nodes(links: list[SwitchLink]) -> tuple[list[str], list[str]]:
    return sorted({link.host for link in links}), sorted({link.switch for link in links})


def to_dot(links: Iterable[SwitchLink]) -> str:
    """An undirected graph: hosts as boxes, switches as ellipses, one edge per cabled NIC."""
    links = list(links)
    hosts, switches = _nodes(links)
    lines = ["graph topology {", "  rankdir=LR;", "  node [fontname=Helvetica];"]
    lines += [f"  {_quote('host:' + host)} [label={_quote(host)}, shape=box];" for host in hosts]
    lines += [f"  {_quote('switch:' + switch)} [label={_quote(switch)}, shape=ellipse];" for switch in switches]
    for link in links:
        label = f"{link.interface} - {link.port}"
        lines.append(f"  {_quote('host:' + link.host)} -- {_quote('switch:' + link.switch)} [label={_quote(label)}];")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _mermaid_id(prefix: str, name: str) -> str:
    return prefix + re.sub(r"\W", "_", name)


def to_mermaid(links: Iterable[SwitchLink]) -> str:
    """The same graph as :func:`to_dot`, as a Mermaid flowchart."""
    links = list(links)
    hosts, switches = _nodes(links)
    lines = ["flowchart LR"]
    lines += [f'  {_mermaid_id("h_", host)}["{host}"]' for host in hosts]
    lines += [f'  {_mermaid_id("s_", switch)}(["{switch}"])' for switch in switches]
    for link in links:
        label = f"{link.interface} - {link.port}".replace('"', "'")
        lines.append(f'  {_mermaid_id("h_", link.host)} ---|"{label}"| {_mermaid_id("s_", link.switch)}')
    return "\n".join(lines) + "\n"

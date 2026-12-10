# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""What discovery found as a cluster configuration file, merged into an existing one, with placeholders to fill."""

import copy
import ipaddress
import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pyaml_env import parse_config

from ...cluster_config import PLACEHOLDER, ClusterConfigError, parse_cluster_config
from .network import Classified, Role
from .parsers import HostFacts
from .switches import DiscoveredSwitch, SwitchLink

__all__ = [
    "EnvTag",
    "InventoryDraft",
    "build_inventory",
    "dump_inventory",
    "load_inventory_yaml",
    "resolve_env",
]


class EnvTag(str):
    """An ``!ENV ${VAR}`` value, kept as written so a rewritten file never holds the secret."""


class _Loader(yaml.SafeLoader):
    pass


class _Dumper(yaml.SafeDumper):
    pass


_Loader.add_constructor("!ENV", lambda loader, node: EnvTag(loader.construct_scalar(node)))
_Dumper.add_representer(EnvTag, lambda dumper, value: dumper.represent_scalar("!ENV", str(value)))


def load_inventory_yaml(path: Path) -> dict[str, Any]:
    """A cluster configuration file as plain data, with ``!ENV`` values left unresolved as :class:`EnvTag`."""
    try:
        data = yaml.load(Path(path).read_text(), Loader=_Loader)
    except (OSError, yaml.YAMLError) as exc:
        raise ClusterConfigError(f"cannot read inventory {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ClusterConfigError(f"inventory {path}: expected a mapping at the top level")
    return data


def resolve_env(value: Any) -> Any:
    """*value* with every :class:`EnvTag` in it resolved from the environment, as ``load_cluster_config`` does."""
    return parse_config(data=yaml.dump(value, Dumper=_Dumper, sort_keys=False), default_value="")


@dataclass
class InventoryDraft:
    """The file to write, and what a person has to look at before using it."""

    data: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def placeholders(self) -> list[str]:
        return list(_placeholder_paths(self.data))


def _placeholder_paths(value: Any, path: str = "") -> Iterable[str]:
    if value == PLACEHOLDER:
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _placeholder_paths(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _placeholder_paths(item, f"{path}[{index}]")


def _first_address(classified: Classified) -> str | None:
    return classified.interface.addresses[0] if classified.interface.addresses else None


def _primary_frontend(facts: HostFacts, frontend: Sequence[Classified]) -> Classified | None:
    """The frontend NIC the host is reached through: the SSH session's, else the default route's."""
    for item in frontend:
        if facts.carries_ssh_session(item.interface):
            return item
    default_devices = [dev for dev, _ in facts.default_routes]
    for item in frontend:
        if item.interface.name in default_devices:
            return item
    return next((item for item in frontend if item.interface.addresses), frontend[0] if frontend else None)


def _provisioning(facts: HostFacts, primary: Classified | None) -> dict[str, Any]:
    address = _first_address(primary) if primary else None
    gateway = next((gw for dev, gw in facts.default_routes if primary and dev == primary.interface.name and gw), None)
    network = ipaddress.ip_interface(address) if address else None
    return {
        "hostname": facts.hostname,
        "mac": (primary.interface.mac if primary else None) or PLACEHOLDER,
        "ip": str(network.ip) if network else PLACEHOLDER,
        "gateway": gateway or PLACEHOLDER,
        "netmask": str(network.netmask) if network else PLACEHOLDER,
    }


def _switch_port(links: Mapping[tuple[str, str], SwitchLink], host: str, interface: str) -> dict[str, str] | None:
    link = links.get((host, interface))
    return {"name": link.switch, "port": link.port} if link else None


def _without_none(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if value is not None}


def _interfaces(
    facts: HostFacts, classified: Sequence[Classified], links: Mapping[tuple[str, str], SwitchLink], notes: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frontend, backend = [], []
    used_macs: set[str] = set()
    ordered = sorted(classified, key=lambda c: (not c.interface.addresses, c.interface.name))
    for item in ordered:
        interface = item.interface
        where = f"{facts.hostname}/{interface.name}"
        if item.role is Role.UNCLASSIFIED:
            notes.append(f"{where}: not listed, {item.reason}")
            continue
        if not interface.mac:
            notes.append(f"{where}: not listed, it has no Ethernet MAC ({interface.link_type or 'unknown'} link)")
            continue
        mac = interface.mac.lower()
        if mac in used_macs:
            continue
        used_macs.add(mac)
        common = {
            "interface": interface.name,
            "speedMbps": interface.speed_mbps,
            "switch": _switch_port(links, facts.hostname, interface.name),
        }
        if item.role is Role.FRONTEND:
            frontend.append(_without_none({"mac": mac, "address": _first_address(item), **common}))
        else:
            address = _first_address(item)
            if address is None:
                notes.append(f"{where}: backend NIC has no IPv4 address; fill in its address")
            backend.append(
                _without_none(
                    {"mac": mac, "address": address or PLACEHOLDER, **common, "rdmaDevice": interface.rdma_device}
                )
            )
    return frontend, backend


def _hardware(facts: HostFacts) -> dict[str, Any]:
    cpu = facts.cpu
    return _without_none(
        {
            "cpu": _without_none(
                {
                    "model": cpu.model,
                    "vendor": cpu.vendor,
                    "sockets": cpu.sockets,
                    "coresPerSocket": cpu.cores_per_socket,
                    "threads": cpu.threads,
                    "maxMhz": cpu.max_mhz,
                }
            )
            if cpu
            else None,
            "memoryGib": facts.memory_gib,
            "gpus": [
                _without_none(
                    {
                        "index": gpu.index,
                        "vendor": gpu.vendor,
                        "model": gpu.model,
                        "vramMib": gpu.vram_mib,
                        "pciBusId": gpu.pci_bus_id,
                    }
                )
                for gpu in facts.gpus
            ],
        }
    )


def machine_entry(
    facts: HostFacts, classified: Sequence[Classified], links: Mapping[tuple[str, str], SwitchLink], notes: list[str]
) -> dict[str, Any]:
    """One ``machines`` entry for *facts*, with placeholders for what discovery cannot know."""
    frontend_items = [c for c in classified if c.role is Role.FRONTEND]
    primary = _primary_frontend(facts, frontend_items)
    if primary is None:
        notes.append(f"{facts.hostname}: no frontend interface found; fill in provisioning")
    frontend, backend = _interfaces(facts, classified, links, notes)
    entry: dict[str, Any] = {
        "name": facts.hostname,
        "bmc": {"host": facts.bmc_address or PLACEHOLDER, "username": PLACEHOLDER, "password": PLACEHOLDER},
        "provisioning": _provisioning(facts, primary),
    }
    if backend:
        entry["backendInterfaces"] = backend
    if frontend:
        entry["frontendInterfaces"] = frontend
    entry["hardware"] = _hardware(facts)
    entry["software"] = dict(facts.software)
    notes.extend(f"{facts.hostname}: {warning}" for warning in facts.warnings)
    return entry


def _list_key(items: list[Any]) -> str | None:
    return next((key for key in ("mac", "name", "cidr") if all(key in item for item in items)), None)


def _key_value(item: dict[str, Any], key: str) -> Any:
    return str(item[key]).lower() if key == "mac" else item[key]


def _merge(existing: Any, discovered: Any, path: str, notes: list[str]) -> Any:
    """*existing* with the gaps filled from *discovered*; a placeholder counts as a gap."""
    if existing is None or existing == PLACEHOLDER or existing == []:
        return discovered if discovered is not None else existing
    if isinstance(existing, dict) and isinstance(discovered, dict):
        merged = dict(existing)
        for key, value in discovered.items():
            merged[key] = _merge(existing.get(key), value, f"{path}.{key}", notes)
        return merged
    if isinstance(existing, list) and isinstance(discovered, list):
        key = _list_key(existing)
        if key and _list_key(discovered) == key:
            by_key = {_key_value(item, key): item for item in discovered}
            merged_list = []
            for item in existing:
                found = by_key.pop(_key_value(item, key), None)
                if found is None:
                    notes.append(f"{path}[{item[key]}]: in the inventory but not found; kept as written")
                merged_list.append(_merge(item, found, f"{path}[{item[key]}]", notes))
            return merged_list + list(by_key.values())
        if discovered and existing != discovered:
            found = len(discovered)
            notes.append(f"{path}: kept the inventory's {len(existing)} item(s); discovery found a different {found}")
        return existing
    same_mac = path.endswith(".mac") and str(existing).lower() == str(discovered).lower()
    if (
        discovered not in (None, PLACEHOLDER)
        and not isinstance(existing, EnvTag)
        and existing != discovered
        and not same_mac
    ):
        notes.append(f"{path}: kept {existing!r} from the inventory; discovery found {discovered!r}")
    return existing


def _match_existing(entry: Mapping[str, Any], existing: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    macs = {entry["provisioning"].get("mac")} | {i["mac"] for i in entry.get("frontendInterfaces", [])}
    macs |= {i["mac"] for i in entry.get("backendInterfaces", [])}
    for machine in existing:
        provisioning = machine.get("provisioning") or {}
        if machine.get("name") == entry["name"]:
            return machine
        if provisioning.get("ip") not in (None, PLACEHOLDER) and provisioning.get("ip") == entry["provisioning"]["ip"]:
            return machine
        if str(provisioning.get("mac", "")).lower() in macs:
            return machine
    return None


def _switch_entries(
    existing: Sequence[dict[str, Any]], discovered: Mapping[str, DiscoveredSwitch], notes: list[str]
) -> list[dict[str, Any]]:
    entries = [dict(switch) for switch in existing]
    known = {switch.get("name") for switch in existing} | {switch.get("ip") for switch in existing}
    for switch in discovered.values():
        if switch.name in known or (switch.mgmt_address and switch.mgmt_address in known):
            continue
        entries.append(
            {
                "name": switch.name,
                "type": switch.type or PLACEHOLDER,
                "ip": switch.mgmt_address or PLACEHOLDER,
                "username": PLACEHOLDER,
                "password": PLACEHOLDER,
            }
        )
        notes.append(f"switch {switch.name}: found through LLDP; add its credentials, or remove the entry")
    return entries


def build_inventory(
    hosts: Sequence[HostFacts],
    classified: Mapping[str, Sequence[Classified]],
    links: Iterable[SwitchLink],
    switches: Mapping[str, DiscoveredSwitch],
    subnets: Mapping[str, str],
    existing: Mapping[str, Any] | None = None,
) -> InventoryDraft:
    """The cluster configuration file for *hosts*, merged into *existing* when given."""
    notes: list[str] = []
    existing = copy.deepcopy(dict(existing or {}))
    by_interface: dict[tuple[str, str], SwitchLink] = {}
    for link in links:
        by_interface.setdefault((link.host, link.interface), link)

    unmatched = list(existing.get("machines") or [])
    machines = []
    for facts in hosts:
        entry = machine_entry(facts, classified.get(facts.hostname, ()), by_interface, notes)
        if (previous := _match_existing(entry, unmatched)) is not None:
            unmatched = [machine for machine in unmatched if machine is not previous]
            entry = _merge(previous, entry, f"machines[{previous.get('name')}]", notes)
        machines.append(entry)
    for machine in unmatched:
        machines.append(machine)
        notes.append(f"machines[{machine.get('name')}]: in the inventory but not reached; kept as written")

    general = existing.get("general") or {}
    data: dict[str, Any] = {
        "general": {key: general.get(key, PLACEHOLDER) for key in ("osImageUrl", "osUsername", "osPassword")} | general,
        "machines": machines,
    }
    if switch_entries := _switch_entries(existing.get("switches") or [], switches, notes):
        data["switches"] = switch_entries
    discovered_subnets = [{"cidr": cidr, "role": role} for cidr, role in subnets.items()]
    if merged_subnets := _merge(existing.get("subnets") or [], discovered_subnets, "subnets", notes):
        data["subnets"] = merged_subnets
    data |= {key: value for key, value in existing.items() if key not in data}

    draft = InventoryDraft(data, notes)
    draft.problems = _problems(data)
    return draft


def _problems(data: dict[str, Any]) -> list[str]:
    """What still stops the file loading, besides its placeholders."""
    try:
        parse_cluster_config(resolve_env(_fill_placeholders(data, itertools.count(1))))
    except ClusterConfigError as exc:
        return [problem for problem in str(exc).split("; ") if problem]
    return []


def _stand_in(key: str, n: int) -> str:
    """A unique value that passes *key*'s field rules, in place of a placeholder."""
    address = ipaddress.IPv4Address("198.18.0.0") + n
    return {
        "ip": str(address),
        "gateway": str(address),
        "host": str(address),
        "netmask": "255.255.255.0",
        "address": f"{address}/24",
        "mac": f"02:00:00:{n >> 16 & 0xFF:02x}:{n >> 8 & 0xFF:02x}:{n & 0xFF:02x}",
        "type": "nvidia-cumulus",
    }.get(key, f"stand-in-{n}")


def _fill_placeholders(value: Any, counter: Iterator[int]) -> Any:
    if isinstance(value, dict):
        return {
            k: _stand_in(k, next(counter)) if v == PLACEHOLDER else _fill_placeholders(v, counter)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_fill_placeholders(v, counter) for v in value]
    return value


_HEADER = """\
Cluster configuration written by `production-test discover`.

Review it before use: replace every {placeholder} (the file will not load until none
is left), check the interfaces each machine lists, and delete what does not apply.
Then check it with `production-test inventory validate <file>`.
"""


def dump_inventory(draft: InventoryDraft) -> str:
    """The draft as YAML, its review notes and remaining problems as a header comment."""
    lines = _HEADER.format(placeholder=PLACEHOLDER).splitlines()
    if placeholders := draft.placeholders:
        lines += ["", f"{len(placeholders)} placeholder(s) to replace."]
    if draft.problems:
        lines += ["", "Problems besides placeholders:", *(f"  - {problem}" for problem in draft.problems)]
    if draft.notes:
        lines += ["", "Review notes:", *(f"  - {note}" for note in draft.notes)]
    header = "\n".join(f"# {line}".rstrip() for line in lines)
    body = yaml.dump(draft.data, Dumper=_Dumper, sort_keys=False, default_flow_style=False, width=120)
    return f"{header}\n\n{body}"

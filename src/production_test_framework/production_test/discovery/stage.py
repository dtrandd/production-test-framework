# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The discovery stage: probe every host, then write the inventory, topology and raw results."""

import dataclasses
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import RenderableType

from ...cluster_config import Switch, is_filled, validation_messages
from ...helper import parallel_map
from ...host import Host, PasswordHost, describe_ssh_failure, is_auth_failure
from ...switch.models import NetworkSwitchStatus, Port
from ...switch.switch_status import create_switch
from ..runner import EventSink, RunContext, State, StatusEvent
from . import network, seeds, switches, topology
from .inventory import InventoryDraft, build_inventory, dump_inventory, load_inventory_yaml, resolve_env
from .parsers import HostFacts, parse_host_facts
from .probe import probe_host
from .report import render_summary
from .switches import DiscoveredSwitch, SwitchLink, port_state

__all__ = ["DiscoveryError", "DiscoveryResult", "DiscoveryStage"]

_log = logging.getLogger(__name__)


class DiscoveryError(Exception):
    """Discovery cannot start: no targets, or a sweep too large to run."""


@dataclass(frozen=True)
class _Failure:
    reason: str
    auth: bool


def _with_host_key_default(options: list[str]) -> list[str]:
    """*options*, accepting a host key seen for the first time unless they say otherwise; a changed key still fails."""
    if any(option.lower().startswith("stricthostkeychecking") for option in options):
        return list(options)
    return [*options, "StrictHostKeyChecking=accept-new"]


_PASSWORD_HINT = "rerun with --ask-password to log in with a password"
_TERMINAL_HINT = "rerun on a terminal (docker run -it) with --ask-password to log in with a password"


@dataclass
class DiscoveryResult:
    hosts: list[HostFacts] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    raw: dict[str, dict[str, str]] = field(default_factory=dict)
    classified: dict[str, list[network.Classified]] = field(default_factory=dict)
    links: list[SwitchLink] = field(default_factory=list)
    ports: dict[tuple[str, str], Port] = field(default_factory=dict)
    lldp_switches: dict[str, DiscoveredSwitch] = field(default_factory=dict)
    switch_status: dict[str, NetworkSwitchStatus] = field(default_factory=dict)
    link_problems: list[str] = field(default_factory=list)
    draft: InventoryDraft | None = None
    files: dict[str, Path] = field(default_factory=dict)


def _inventory_macs(inventory: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    frontend, backend = [], []
    for machine in (inventory or {}).get("machines") or []:
        frontend.append(str((machine.get("provisioning") or {}).get("mac", "")))
        frontend += [str(i.get("mac", "")) for i in machine.get("frontendInterfaces") or []]
        backend += [str(i.get("mac", "")) for i in machine.get("backendInterfaces") or []]
    return [m for m in frontend if is_filled(m)], [m for m in backend if is_filled(m)]


def _queryable_switches(inventory: dict[str, Any] | None) -> tuple[list[Switch], list[str]]:
    """The inventory's switches, and a note for each whose entry is not complete enough to query."""
    found, notes = [], []
    for entry in resolve_env((inventory or {}).get("switches") or []):
        try:
            found.append(Switch.model_validate(entry))
        except ValidationError as exc:
            notes.append(f"switch {entry.get('name')}: not queried ({validation_messages(exc)[0]})")
    return found, notes


def _link_problems(result: DiscoveryResult) -> list[str]:
    """A note for each frontend or backend NIC whose link is down, and each switch port a host is cabled to that is."""
    problems = [
        f"{host}/{item.interface.name}: {item.role} NIC link is down ({item.interface.link})"
        for host, items in result.classified.items()
        for item in network.links_down(items)
    ]
    for link in result.links:
        state = port_state(result.ports.get((link.switch, link.port)))
        if state not in (None, "up"):
            problems.append(f"{link.switch}/{link.port}: switch port to {link.host}/{link.interface} is {state}")
    return problems


#: One ssh session per probe, so no ControlMaster is left running after the run.
_ONE_SESSION_HOST = partial(Host, share_connection=False)


class DiscoveryStage:
    """Find out what the cluster is made of, and write it down as an inventory to review."""

    name = "discover"

    def __init__(
        self,
        host_factory: Callable[..., Host] = _ONE_SESSION_HOST,
        switch_factory: Callable[..., Any] | None = None,
        sweeper: Callable[..., list[str]] = seeds.sweep,
        password_host_factory: Callable[..., Host] = PasswordHost,
    ):
        self.host_factory = host_factory
        self.password_host_factory = password_host_factory
        self.switch_factory = switch_factory or create_switch
        self.sweeper = sweeper

    def _targets(self, ctx: RunContext, inventory: dict[str, Any] | None, emit: EventSink) -> list[str]:
        settings = ctx.settings
        addresses = [*settings.seeds.hosts, *seeds.inventory_addresses(inventory)]
        if settings.seeds.cidrs:
            emit(StatusEvent(self.name, "sweep", State.RUNNING, ", ".join(settings.seeds.cidrs)))
            try:
                found = self.sweeper(settings.seeds.cidrs, timeout=settings.discovery.scan_timeout)
            except ValueError as exc:
                raise DiscoveryError(str(exc)) from exc
            emit(StatusEvent(self.name, "sweep", State.DONE, f"{len(found)} address(es) answered on port 22"))
            addresses += found
        return list(dict.fromkeys(addresses))

    def _probe(
        self, target: str, host: Host, ctx: RunContext, emit: EventSink, detail: str = "probing"
    ) -> HostFacts | _Failure:
        emit(StatusEvent(self.name, target, State.RUNNING, detail))
        try:
            return self._probe_and_parse(target, host, ctx, emit)
        except Exception as exc:  # one host's unexpected output must not lose the other hosts' results
            _log.debug("probing %s failed", target, exc_info=True)
            reason = f"probe failed: {type(exc).__name__}: {exc}"
            emit(StatusEvent(self.name, target, State.FAIL, reason))
            return _Failure(reason, False)
        finally:
            if close := getattr(host, "close", None):
                close()

    def _probe_and_parse(self, target: str, host: Host, ctx: RunContext, emit: EventSink) -> HostFacts | _Failure:
        sections, result = probe_host(host, timeout=ctx.settings.ssh.timeout)
        if not sections:
            reason = describe_ssh_failure(result, target.rpartition("@")[2])
            emit(StatusEvent(self.name, target, State.FAIL, reason))
            return _Failure(reason, is_auth_failure(result))
        facts = parse_host_facts(target, sections)
        ctx.results[self.name].raw[target] = sections
        summary = f"{facts.hostname}: {facts.gpu_summary()}"
        state = State.WARN if facts.warnings else State.DONE
        emit(StatusEvent(self.name, target, state, "; ".join([summary, *facts.warnings])))
        return facts

    def _key_probe(self, target: str, ctx: RunContext, emit: EventSink) -> HostFacts | _Failure:
        ssh = ctx.settings.ssh
        host = self.host_factory(seeds.ssh_target(target, ssh.user), ssh_options=_with_host_key_default(ssh.options))
        return self._probe(target, host, ctx, emit)

    def _password_probe(
        self, target: str, user: str, password: str, ctx: RunContext, emit: EventSink
    ) -> HostFacts | _Failure:
        host = self.password_host_factory(target.rpartition("@")[2], password, username=user)
        return self._probe(target, host, ctx, emit, f"password login as {user}")

    def _password_rounds(
        self, ctx: RunContext, emit: EventSink, outcomes: dict[str, HostFacts | _Failure]
    ) -> dict[str, HostFacts | _Failure]:
        """Ask for a username and password for the hosts that refused key auth, until none do or the user stops."""
        ssh = ctx.settings.ssh
        default_user = ssh.user
        while ctx.ask_credentials is not None:
            refused = [t for t, o in outcomes.items() if isinstance(o, _Failure) and o.auth]
            if not refused:
                break
            answer = ctx.ask_credentials(refused, default_user)
            if not answer or not answer[0]:
                break
            user, password = answer
            default_user = user
            _log.info("retrying %d host(s) with a password login as %s", len(refused), user)

            retried = parallel_map(
                lambda t, u=user, p=password: self._password_probe(t, u, p, ctx, emit), refused, ssh.concurrency
            )
            outcomes.update(zip(refused, retried, strict=True))

        hint = _PASSWORD_HINT if not ssh.ask_password else _TERMINAL_HINT if ctx.ask_credentials is None else None
        for target, outcome in outcomes.items():
            if hint and isinstance(outcome, _Failure) and outcome.auth:
                outcomes[target] = _Failure(f"{outcome.reason}; {hint}", True)
                emit(StatusEvent(self.name, target, State.FAIL, outcomes[target].reason))
        return outcomes

    def run(self, ctx: RunContext, emit: EventSink) -> State:
        settings = ctx.settings
        inventory = load_inventory_yaml(settings.inventory) if settings.inventory else None
        targets = self._targets(ctx, inventory, emit)
        if not targets:
            raise DiscoveryError("nothing to discover: set seeds.hosts, seeds.cidrs or an inventory")
        for target in targets:
            emit(StatusEvent(self.name, target, State.PENDING))

        result = DiscoveryResult()
        ctx.results[self.name] = result
        probed = parallel_map(lambda t: self._key_probe(t, ctx, emit), targets, settings.ssh.concurrency)
        outcomes = dict(zip(targets, probed, strict=True))
        outcomes = self._password_rounds(ctx, emit, outcomes)
        seen: set[str] = set()
        for target, outcome in outcomes.items():
            if isinstance(outcome, _Failure):
                result.failures[target] = outcome.reason
            elif outcome.hostname in seen:
                _log.warning("%s is %s, which another address already reached; skipped", target, outcome.hostname)
            else:
                seen.add(outcome.hostname)
                result.hosts.append(outcome)
        if not result.hosts:
            return State.FAIL

        self._analyse(ctx, inventory, result, emit)
        self._write_files(ctx.output_dir, result)
        warned = result.failures or result.link_problems or any(h.warnings for h in result.hosts)
        return State.WARN if warned else State.DONE

    def _analyse(self, ctx: RunContext, inventory: dict[str, Any] | None, result: DiscoveryResult, emit: EventSink):
        """Classify the hosts' interfaces, place them on switch ports, and draft the inventory."""
        settings = ctx.settings.discovery
        frontend_macs, backend_macs = _inventory_macs(inventory)
        result.classified = {
            facts.hostname: network.classify_interfaces(
                facts, settings.frontend_cidrs, settings.backend_cidrs, frontend_macs, backend_macs
            )
            for facts in result.hosts
        }
        found_subnets, notes = network.subnets(item for items in result.classified.values() for item in items)

        links, found_switches = switches.links_from_lldp(result.hosts)
        result.lldp_switches = found_switches
        if settings.query_switches:
            links, switch_notes = self._add_switch_links(inventory, result, links, emit)
            notes += switch_notes
        if not links:
            notes.append("no switch links found: install lldpd on the hosts, or set discovery.querySwitches")
        result.links = links
        result.link_problems = _link_problems(result)

        draft = build_inventory(result.hosts, result.classified, links, found_switches, found_subnets, inventory)
        draft.notes += notes + result.link_problems
        draft.notes += [f"{target}: not reached ({reason})" for target, reason in result.failures.items()]
        result.draft = draft

    def _add_switch_links(
        self, inventory: dict[str, Any] | None, result: DiscoveryResult, links: list[SwitchLink], emit: EventSink
    ) -> tuple[list[SwitchLink], list[str]]:
        """*links* plus those the inventory switches' MAC tables give for NICs LLDP did not place."""
        queryable, notes = _queryable_switches(inventory)
        for switch in queryable:
            emit(StatusEvent(self.name, f"switch {switch.name}", State.RUNNING, "reading MAC table, ports and status"))
        readout = switches.read_switches(result.hosts, queryable, self.switch_factory)
        result.ports, result.switch_status = readout.ports, readout.status
        for switch in queryable:
            failures = [note for note in readout.notes if note.startswith(f"switch {switch.name}:")]
            status = readout.status.get(switch.name)
            detail = "; ".join(failures) or (f"{status.model}, {status.software_version}" if status else "")
            emit(StatusEvent(self.name, f"switch {switch.name}", State.WARN if failures else State.DONE, detail))
        placed = {(link.host, link.interface) for link in links}
        added = [link for link in readout.links if (link.host, link.interface) not in placed]
        return links + added, notes + readout.notes

    @staticmethod
    def _write_files(out: Path, result: DiscoveryResult) -> None:
        out.mkdir(parents=True, exist_ok=True)
        files = {"inventory": out / "discovered-inventory.yaml", "raw": out / "discovery.json"}
        text = dump_inventory(result.draft)
        if files["inventory"].exists() and files["inventory"].read_text() != text:
            files["previous inventory"] = files["inventory"].replace(out / "discovered-inventory.yaml.bak")
            _log.warning(
                "kept the previous inventory as %s; pass it with --inventory to keep its values",
                files["previous inventory"],
            )
        files["inventory"].write_text(text)
        raw = {
            facts.hostname: {
                "target": facts.target,
                "facts": dataclasses.asdict(facts),
                "sections": result.raw.get(facts.target, {}),
            }
            for facts in result.hosts
        }
        ports: dict[str, dict[str, Any]] = {}
        for (switch, port_id), port in result.ports.items():
            ports.setdefault(switch, {})[port_id] = dataclasses.asdict(port)
        found = {
            name: {"lldpDescription": switch.description, "status": None}
            for name, switch in result.lldp_switches.items()
        }
        for name, status in result.switch_status.items():
            found.setdefault(name, {"lldpDescription": None})["status"] = dataclasses.asdict(status)
        raw_json = {"hosts": raw, "switches": found, "switchPorts": ports, "failures": result.failures}
        files["raw"].write_text(json.dumps(raw_json, indent=2, default=str))
        if result.links:
            files |= {"dot": out / "topology.dot", "mermaid": out / "topology.mmd"}
            files["dot"].write_text(topology.to_dot(result.links))
            files["mermaid"].write_text(topology.to_mermaid(result.links))
        result.files = files
        for name, path in files.items():
            _log.info("wrote %s: %s", name, path)

    def summary(self, ctx: RunContext) -> RenderableType | None:
        result: DiscoveryResult | None = ctx.results.get(self.name)
        if result is None or not (result.hosts or result.failures):
            return None
        return render_summary(result)

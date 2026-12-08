# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Load and validate a cluster configuration file: the inventory of a cluster under test.

The file lists the machines under test, the switches in front of them, the tenants the
machines belong to and, optionally, what discovery found on each machine (hardware,
installed software, network interfaces) and the subnets the cluster uses.

YAML keys are camelCase. Values may be literal or ``!ENV ${VAR}``, resolved at load time.
Everything but ``general`` and ``machines`` is optional, so a file used only for
provisioning can leave the rest out.

Per-field rules live on the models below. Rules across records (unique names, unique
MACs, tenant membership) live in the ``_ClusterSpec`` validators.
"""

from __future__ import annotations

import ipaddress
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pyaml_env import parse_config
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic.alias_generators import to_camel

__all__ = [
    "PLACEHOLDER",
    "BackendInterface",
    "BmcConfig",
    "ClusterConfig",
    "ClusterConfigError",
    "Cpu",
    "FrontendInterface",
    "GeneralConfig",
    "Gpu",
    "Hardware",
    "Machine",
    "Provisioning",
    "Software",
    "Subnet",
    "Switch",
    "SwitchPort",
    "SwitchType",
    "Tenant",
    "is_filled",
    "load_cluster_config",
    "parse_cluster_config",
    "validation_messages",
]

#: Marks an intentionally unset value; a file still holding one does not load.
PLACEHOLDER = "CHANGEME"


def is_filled(value: Any) -> bool:
    """Whether *value* is set to something other than the placeholder."""
    return value not in (None, "", PLACEHOLDER)


class SwitchType(StrEnum):
    """Switch drivers ``switch_status.create_switch`` can build a client for."""

    NVIDIA_CUMULUS = "nvidia-cumulus"
    ARISTA_EOS = "arista-eos"
    CISCO_NXOS = "cisco-nxos"
    OPENCONFIG = "openconfig"


class ClusterConfigError(Exception):
    """A configuration file failed validation. The message carries the field path."""


def _reject_placeholder(value: str) -> str:
    if value == PLACEHOLDER:
        raise ValueError(f"is still the {PLACEHOLDER} placeholder")
    return value


def _valid_ipv4(value: str) -> str:
    ipaddress.IPv4Address(value)
    return value


def _valid_netmask(value: str) -> str:
    ipaddress.IPv4Network(f"0.0.0.0/{value}")
    return value


def _valid_playbook_name(value: str) -> str:
    if "/" in value or "\\" in value or value in (".", ".."):
        raise ValueError("must be a bare file name, not a path")
    if not value.lower().endswith((".yml", ".yaml")):
        raise ValueError("must end in .yml or .yaml")
    return value


def _valid_cidr(value: str) -> str:
    # A bare address would silently become a /32 under `ip addr add`.
    if "/" not in value:
        raise ValueError("must include a prefix length, e.g. 10.0.0.1/24")
    ipaddress.IPv4Interface(value)
    return value


def _valid_network(value: str) -> str:
    ipaddress.ip_network(value)
    return value


#: A required, non-blank string that is not still a placeholder.
Text = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
    AfterValidator(_reject_placeholder),
]
Ipv4 = Annotated[Text, AfterValidator(_valid_ipv4)]
Netmask = Annotated[Text, AfterValidator(_valid_netmask)]
Cidr = Annotated[Text, AfterValidator(_valid_cidr)]
Network = Annotated[Text, AfterValidator(_valid_network)]
Mac = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}$"),
    AfterValidator(str.lower),
]
PciAddress = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$"),
    AfterValidator(str.lower),
]
PlaybookName = Annotated[Text, AfterValidator(_valid_playbook_name)]


class _Model(BaseModel):
    """Shared model behaviour: camelCase YAML keys, no unknown keys, immutable."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        extra="forbid",
        frozen=True,
    )


class GeneralConfig(_Model):
    """Provisioning parameters shared by every machine in the cluster."""

    os_image_url: Text
    os_username: Text
    os_password: Text


class BmcConfig(_Model):
    """Baseboard management controller (Redfish) connection details."""

    host: Text
    username: Text
    password: Text
    port: StrictInt | None = None
    # to_camel would give 'insecureTls'.
    insecure_tls: StrictBool = Field(default=False, alias="insecureTLS")
    auth_type: Text = "inline"


class Provisioning(_Model):
    """The frontend (PXE/DHCP) interface a machine is provisioned and reached through."""

    mac: Mac
    ip: Ipv4
    gateway: Ipv4
    netmask: Netmask
    install_disk: Text | None = None
    hostname: Text | None = None
    arch: Text | None = None
    name_servers: tuple[Ipv4, ...] = ()
    uefi: StrictBool | None = None


class SwitchPort(_Model):
    """The switch port a NIC is cabled to."""

    name: Text
    port: Text


class FrontendInterface(_Model):
    """A management or service NIC, as discovery found it."""

    mac: Mac
    interface: Text | None = None
    address: Cidr | None = None
    speed_mbps: NonNegativeInt | None = None
    switch: SwitchPort | None = None


class BackendInterface(_Model):
    """A data-plane NIC. The Linux interface is resolved by MAC; *name* is a display label."""

    mac: Mac
    address: Cidr
    name: Text | None = None
    interface: Text | None = None
    speed_mbps: NonNegativeInt | None = None
    rdma_device: Text | None = None
    switch: SwitchPort | None = None


class Cpu(_Model):
    """A machine's processors: all sockets hold the same model."""

    model: Text
    vendor: Text | None = None
    sockets: NonNegativeInt | None = None
    cores_per_socket: NonNegativeInt | None = None
    threads: NonNegativeInt | None = None
    max_mhz: NonNegativeFloat | None = None


class Gpu(_Model):
    """One GPU. *vram_mib* is None when no driver reported it."""

    index: NonNegativeInt
    vendor: Literal["nvidia", "amd"]
    model: Text
    vram_mib: NonNegativeInt | None = None
    pci_bus_id: PciAddress | None = None


class Hardware(_Model):
    """What a machine is built from."""

    cpu: Cpu | None = None
    memory_gib: NonNegativeFloat | None = None
    gpus: tuple[Gpu, ...] = ()


class Software(_Model):
    """Installed versions of the stack a GPU test depends on; None means not installed."""

    os: Text | None = None
    kernel: Text | None = None
    gpu_driver: Text | None = None
    cuda: Text | None = None
    nccl: Text | None = None
    cudnn: Text | None = None
    amdgpu_driver: Text | None = None
    rocm: Text | None = None
    hip: Text | None = None
    rccl: Text | None = None
    ofed: Text | None = None
    rdma_core: Text | None = None
    container_runtime: Text | None = None
    nvidia_container_toolkit: Text | None = None
    amd_container_toolkit: Text | None = None
    fabric_manager: Text | None = None
    dcgm: Text | None = None


class Machine(_Model):
    """A machine under test, plus the cluster-wide general config it provisions with."""

    name: Text
    general: GeneralConfig
    bmc: BmcConfig
    provisioning: Provisioning
    backend_interfaces: tuple[BackendInterface, ...] = ()
    frontend_interfaces: tuple[FrontendInterface, ...] = ()
    hardware: Hardware | None = None
    software: Software | None = None

    @property
    def macs(self) -> tuple[str, ...]:
        """Every MAC this machine owns, frontend first; the provisioning NIC may also be a frontend interface."""
        frontend = tuple(f.mac for f in self.frontend_interfaces if f.mac != self.provisioning.mac)
        return (self.provisioning.mac, *frontend, *(b.mac for b in self.backend_interfaces))


class Switch(_Model):
    """A managed switch fronting the cluster."""

    name: Text
    type: SwitchType
    ip: Ipv4
    username: Text
    password: Text


class Subnet(_Model):
    """A network the cluster's machines have addresses in."""

    cidr: Network
    role: Literal["frontend", "backend", "other"] = "other"


class Tenant(_Model):
    """
    A named group of machines that may reach each other but no other tenant.

    Built by the parser once machine names are resolved, so *machines* holds the same objects
    as ``ClusterConfig.machines``.
    """

    name: Text
    machines: tuple[Machine, ...]


class ClusterConfig(_Model):
    """A fully validated cluster configuration file."""

    general: GeneralConfig
    machines: tuple[Machine, ...]
    switches: tuple[Switch, ...] = ()
    tenants: tuple[Tenant, ...] = ()
    playbooks: tuple[PlaybookName, ...] = ()
    subnets: tuple[Subnet, ...] = ()

    def machine(self, name: str) -> Machine:
        return _by_name(self.machines, name, "machine")

    def switch(self, name: str) -> Switch:
        return _by_name(self.switches, name, "switch")

    def tenant(self, name: str) -> Tenant:
        return _by_name(self.tenants, name, "tenant")

    def tenant_of(self, machine_name: str) -> Tenant | None:
        """The tenant owning this machine, or None when it belongs to no tenant."""
        for tenant in self.tenants:
            if any(m.name == machine_name for m in tenant.machines):
                return tenant
        return None


def _by_name(items: tuple[Any, ...], name: str, label: str) -> Any:
    for item in items:
        if item.name == name:
            return item
    raise KeyError(f"no {label} named {name!r}")


class _TenantSpec(_Model):
    """A tenant as written in YAML: a name and a list of machine names."""

    name: Text
    machines: tuple[Text, ...] = Field(min_length=1)


class _ClusterSpec(_Model):
    """The configuration file as written. Tenant members are still names at this stage."""

    general: GeneralConfig
    machines: tuple[Machine, ...]
    switches: tuple[Switch, ...] = ()
    tenants: tuple[_TenantSpec, ...] = ()
    playbooks: tuple[PlaybookName, ...] = ()
    subnets: tuple[Subnet, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _push_general_into_machines(cls, data: Any) -> Any:
        """Give every machine the cluster-wide general config, so no machine can override it."""
        if not isinstance(data, dict):
            return data
        machines = data.get("machines")
        if not isinstance(machines, list) or "general" not in data:
            return data
        patched = []
        for machine in machines:
            if isinstance(machine, dict):
                machine = {**machine, "general": data["general"]}
            patched.append(machine)
        return {**data, "machines": patched}

    @model_validator(mode="after")
    def _check_unique(self) -> _ClusterSpec:
        # Not Field(min_length=1): a field error empties the tuple and a length error would bury it.
        if not self.machines:
            raise ClusterConfigError("machines: at least one machine required")
        _reject_duplicates([m.name for m in self.machines], "machines", "machine name")
        _reject_duplicates([mac for m in self.machines for mac in m.macs], "machines", "MAC address")
        _reject_duplicates(
            [b.address for m in self.machines for b in m.backend_interfaces], "machines", "backend address"
        )
        _reject_duplicates([s.name for s in self.switches], "switches", "switch name")
        _reject_duplicates([t.name for t in self.tenants], "tenants", "tenant name")
        _reject_duplicates(list(self.playbooks), "playbooks", "playbook name")
        _reject_duplicates([s.cidr for s in self.subnets], "subnets", "subnet")
        return self

    def resolve_tenants(self) -> tuple[Tenant, ...]:
        """Turn tenant machine names into the Machine objects they refer to."""
        by_name = {m.name: m for m in self.machines}
        claimed: dict[str, str] = {}

        tenants: list[Tenant] = []
        for i, spec in enumerate(self.tenants):
            members: list[Machine] = []
            for j, name in enumerate(spec.machines):
                path = f"tenants[{i}].machines[{j}]"
                if name not in by_name:
                    raise ClusterConfigError(f"{path}: no machine named {name!r} is defined")
                if name in claimed:
                    raise ClusterConfigError(f"{path}: machine {name!r} already belongs to tenant {claimed[name]!r}")
                claimed[name] = spec.name
                members.append(by_name[name])
            tenants.append(Tenant(name=spec.name, machines=tuple(members)))
        return tuple(tenants)


def _reject_duplicates(values: list[str], path: str, label: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ClusterConfigError(f"{path}: duplicate {label} {value!r}")
        seen.add(value)


def _format_location(loc: tuple[Any, ...]) -> str:
    """A pydantic error location as a field path, e.g. ``machines[0].bmc.host``."""
    if not loc:
        return "configuration file"
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


def validation_messages(exc: ValidationError) -> list[str]:
    """Each of *exc*'s errors as ``field.path: message``."""
    return [f"{_format_location(e['loc'])}: {e['msg']}" for e in exc.errors()]


def parse_cluster_config(data: Any) -> ClusterConfig:
    """Validate the already-parsed contents of a configuration file. Raises :class:`ClusterConfigError`."""
    try:
        spec = _ClusterSpec.model_validate(data)
    except ValidationError as exc:
        raise ClusterConfigError("; ".join(validation_messages(exc))) from exc

    return ClusterConfig(
        general=spec.general,
        machines=spec.machines,
        switches=spec.switches,
        tenants=spec.resolve_tenants(),
        playbooks=spec.playbooks,
        subnets=spec.subnets,
    )


def load_cluster_config(path: Path) -> ClusterConfig:
    """
    Read and validate a configuration file, resolving ``!ENV`` tags.

    Raises :class:`ClusterConfigError` for a missing file, bad YAML or a validation failure.
    """
    path = Path(path)
    if not path.is_file():
        raise ClusterConfigError(f"cluster configuration file not found: {path}")
    try:
        data = parse_config(path=str(path), default_value="")
    except yaml.YAMLError as exc:
        raise ClusterConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not data:
        raise ClusterConfigError(f"cluster configuration file is empty: {path}")
    return parse_cluster_config(data)

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Turn the sections the discovery probe printed into facts about the host. Pure functions."""

import ipaddress
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from ... import gpus

__all__ = [
    "CpuInfo",
    "HostFacts",
    "LinkState",
    "LldpLink",
    "NetInterface",
    "parse_bmc_address",
    "parse_host_facts",
    "parse_ip_addr",
    "parse_ip_routes",
    "parse_lldpctl",
    "parse_lscpu",
    "parse_meminfo",
    "parse_software",
]


@dataclass(frozen=True)
class CpuInfo:
    model: str
    vendor: str | None = None
    sockets: int | None = None
    cores_per_socket: int | None = None
    threads: int | None = None
    max_mhz: float | None = None


class LinkState(StrEnum):
    UP = "up"
    NO_CARRIER = "no carrier"
    ADMIN_DOWN = "admin down"


@dataclass(frozen=True)
class NetInterface:
    """A network interface; *addresses* are its IPv4 addresses with prefix, e.g. ``10.0.0.5/24``."""

    name: str
    mac: str | None
    link_type: str = "ether"
    addresses: tuple[str, ...] = ()
    master: str | None = None
    speed_mbps: int | None = None
    physical: bool = False
    rdma_device: str | None = None
    link: LinkState | None = None


@dataclass(frozen=True)
class LldpLink:
    """A switch port the host's *interface* is cabled to, as LLDP announced it."""

    interface: str
    switch_name: str | None
    switch_port: str | None
    chassis_id: str | None = None
    mgmt_address: str | None = None
    description: str | None = None


@dataclass(frozen=True)
class HostFacts:
    """Everything discovery learned about one host."""

    target: str
    hostname: str
    cpu: CpuInfo | None = None
    memory_gib: float | None = None
    gpus: tuple[gpus.GpuDevice, ...] = ()
    interfaces: tuple[NetInterface, ...] = ()
    default_routes: tuple[tuple[str, str | None], ...] = ()
    lldp: tuple[LldpLink, ...] = ()
    software: Mapping[str, str | None] = field(default_factory=dict)
    ssh_address: str | None = None
    bmc_address: str | None = None
    warnings: tuple[str, ...] = ()

    def interface(self, name: str) -> NetInterface | None:
        return next((i for i in self.interfaces if i.name == name), None)

    def gpu_summary(self) -> str:
        counts = Counter(gpu.model for gpu in self.gpus)
        return ", ".join(f"{count}x {model}" for model, count in counts.items()) or "no GPUs"

    def carries_ssh_session(self, interface: NetInterface) -> bool:
        return bool(self.ssh_address) and any(a.split("/")[0] == self.ssh_address for a in interface.addresses)


def _lscpu_fields(text: str) -> dict[str, str]:
    """lscpu's ``field: data`` pairs, from ``lscpu -J`` (flat or nested) or plain ``lscpu``."""
    fields: dict[str, str] = {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for line in text.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields.setdefault(key.strip(), value.strip())
        return fields

    def walk(entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            key = str(entry.get("field", "")).strip().rstrip(":")
            if key and entry.get("data") is not None:
                fields.setdefault(key, str(entry["data"]).strip())
            walk(entry.get("children") or [])

    walk(data.get("lscpu", []) if isinstance(data, dict) else [])
    return fields


def _int(value: str | None) -> int | None:
    return int(value) if value and value.strip().isdigit() else None


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def parse_lscpu(text: str) -> CpuInfo | None:
    fields = _lscpu_fields(text)
    model = next((fields[k] for k in ("Model name", "BIOS Model name") if fields.get(k, "-") != "-"), None)
    if model is None and fields.get("Vendor ID"):
        model = f"{fields['Vendor ID']} CPU"
    if model is None:
        return None
    sockets = _int(fields.get("Socket(s)"))
    cores = _int(fields.get("Core(s) per socket")) or _int(fields.get("Core(s) per cluster"))
    return CpuInfo(
        model=model,
        vendor=fields.get("Vendor ID"),
        sockets=sockets,
        cores_per_socket=cores,
        threads=_int(fields.get("CPU(s)")),
        max_mhz=_float(fields.get("CPU max MHz")),
    )


def parse_meminfo(text: str) -> float | None:
    """MemTotal in GiB, to one decimal place."""
    match = re.search(r"MemTotal:\s*(\d+)\s*kB", text)
    return round(int(match.group(1)) / (1024 * 1024), 1) if match else None


def _json_list(text: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(text) if text else []
    except json.JSONDecodeError:
        return []
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def _link_state(flags: Any) -> LinkState | None:
    """From the interface flags: UP is the admin state, LOWER_UP the carrier."""
    if not isinstance(flags, list):
        return None
    if "UP" not in flags:
        return LinkState.ADMIN_DOWN
    return LinkState.UP if "LOWER_UP" in flags else LinkState.NO_CARRIER


def parse_ip_addr(text: str) -> list[NetInterface]:
    """``ip -j addr``; only IPv4 addresses are kept, since the inventory format is IPv4."""
    interfaces = []
    for entry in _json_list(text):
        addresses = tuple(
            f"{info['local']}/{info['prefixlen']}"
            for info in entry.get("addr_info", [])
            if info.get("family") == "inet" and "local" in info and "prefixlen" in info
        )
        interfaces.append(
            NetInterface(
                name=str(entry.get("ifname", "")),
                mac=(entry.get("address") or None) if entry.get("link_type") == "ether" else None,
                link_type=str(entry.get("link_type", "")),
                addresses=addresses,
                master=entry.get("master"),
                link=_link_state(entry.get("flags")),
            )
        )
    return interfaces


def parse_ip_routes(text: str) -> list[tuple[str, str | None]]:
    """The default routes in ``ip -j route``, as ``(device, gateway)``."""
    return [
        (str(route["dev"]), route.get("gateway"))
        for route in _json_list(text)
        if route.get("dst") == "default" and route.get("dev")
    ]


def _parse_net_sysfs(text: str) -> dict[str, tuple[int | None, bool]]:
    """``name speed phys|virt`` lines: speed in Mb/s (None when unknown), and whether the NIC is physical."""
    found = {}
    for line in text.splitlines():
        if len(parts := line.split()) != 3:
            continue
        name, speed, kind = parts
        found[name] = (int(speed) if speed.isdigit() and int(speed) > 0 else None, kind == "phys")
    return found


def _parse_rdma(text: str) -> dict[str, str]:
    """``rdma_device netdev`` lines, keyed by netdev."""
    return {parts[1]: parts[0] for line in text.splitlines() if len(parts := line.split()) == 2}


def _with_sysfs(interfaces: list[NetInterface], sysfs_text: str, rdma_text: str) -> list[NetInterface]:
    sysfs = _parse_net_sysfs(sysfs_text)
    rdma = _parse_rdma(rdma_text)
    enriched = []
    for interface in interfaces:
        speed, physical = sysfs.get(interface.name, (None, False))
        enriched.append(replace(interface, speed_mbps=speed, physical=physical, rdma_device=rdma.get(interface.name)))
    return enriched


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _scalar(value: Any) -> str | None:
    """lldpctl prints a value as a string, as ``{"value": ...}``, or as a list of either."""
    for item in _as_list(value):
        if isinstance(item, dict):
            item = item.get("value")
        if item not in (None, ""):
            return str(item)
    return None


def _chassis(chassis: Any) -> tuple[str | None, dict[str, Any]]:
    """lldpctl keys the chassis by its system name when it has one."""
    if not isinstance(chassis, dict):
        return None, {}
    if "id" in chassis or "descr" in chassis:
        return _scalar(chassis.get("name")), chassis
    name, details = next(iter(chassis.items()), (None, {}))
    return name, details if isinstance(details, dict) else {}


def parse_lldpctl(text: str) -> list[LldpLink]:
    """``lldpctl -f json``: one link per neighbour, whichever of its JSON shapes lldpd printed."""
    try:
        data = json.loads(text) if text else {}
    except json.JSONDecodeError:
        return []
    interfaces = (data.get("lldp") or {}).get("interface") if isinstance(data, dict) else None
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(interfaces, dict):
        entries = [(name, body) for name, body in interfaces.items() if isinstance(body, dict)]
    elif isinstance(interfaces, list):
        for item in interfaces:
            if isinstance(item, dict) and "name" in item:
                entries.append((str(item["name"]), item))
            elif isinstance(item, dict):
                entries += [(name, body) for name, body in item.items() if isinstance(body, dict)]

    links = []
    for interface, body in entries:
        name, chassis = _chassis(body.get("chassis"))
        port = body.get("port") or {}
        port_id = port.get("id") if isinstance(port, dict) else None
        port_name = _scalar(port_id.get("value") if isinstance(port_id, dict) else port_id)
        if isinstance(port_id, dict) and port_id.get("type") == "mac":
            port_name = _scalar(port.get("descr")) or port_name
        chassis_id = chassis.get("id")
        links.append(
            LldpLink(
                interface=interface,
                switch_name=name,
                switch_port=port_name,
                chassis_id=_scalar(chassis_id.get("value") if isinstance(chassis_id, dict) else chassis_id),
                mgmt_address=next(
                    (a for a in map(str, _as_list(chassis.get("mgmt-ip"))) if _is_ipv4(a)),
                    _scalar(chassis.get("mgmt-ip")),
                ),
                description=_scalar(chassis.get("descr")),
            )
        )
    return links


def _is_ipv4(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return True


def parse_bmc_address(text: str) -> str | None:
    """The BMC's address from ``ipmitool lan print``, or None when unset or unreadable."""
    match = re.search(r"^IP Address\s*:\s*(\S+)", text, re.MULTILINE)
    if not match or not _is_ipv4(match.group(1)) or match.group(1) == "0.0.0.0":
        return None
    return match.group(1)


def _version(text: str, pattern: str = r"\bv?(\d+(?:\.\d+)+)") -> str | None:
    match = re.search(pattern, text, re.MULTILINE)
    return match.group(1) if match else None


def _packages(text: str) -> dict[str, str]:
    """Installed packages from the probe's ``status name version`` lines."""
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "ii":
            found[parts[1]] = parts[2]
    return found


def _package_version(packages: Mapping[str, str], *patterns: str) -> str | None:
    for pattern in patterns:
        for name, version in sorted(packages.items()):
            if re.fullmatch(pattern, name):
                return re.split(r"[-+~]", version.split(":", 1)[-1], maxsplit=1)[0]
    return None


def _header_version(text: str, prefix: str, parts: tuple[str, ...]) -> str | None:
    values = dict(re.findall(rf"#define {prefix}_([A-Z]+)\s+(\d+)", text))
    if not all(part in values for part in parts):
        return None
    return ".".join(values[part] for part in parts)


def _soname_version(ldconfig: str, library: str) -> str | None:
    """The fullest version in the library's ldconfig entries: ``libnccl.so.2.21.5`` beats ``libnccl.so.2``."""
    versions = re.findall(rf"\b{re.escape(library)}\.so\.(\d+(?:\.\d+)*)", ldconfig)
    return max(versions, key=lambda v: (v.count("."), v)) if versions else None


def _os_name(os_release: str) -> str | None:
    fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', os_release, re.MULTILINE))
    return fields.get("PRETTY_NAME") or fields.get("NAME")


def _cuda(sections: Mapping[str, str]) -> str | None:
    try:
        version = json.loads(sections.get("CUDA_JSON") or "{}").get("cuda", {}).get("version")
    except json.JSONDecodeError:
        version = None
    return version or _version(sections.get("NVCC", ""), r"release [\d.]+, V(\d+(?:\.\d+)+)")


def _nvidia_driver(sections: Mapping[str, str]) -> str | None:
    if driver := gpus.parse_driver_versions(sections.get("NVIDIA_SMI_VERSION", "")).get("driver"):
        return driver
    return gpus.parse_kmd_version(sections.get("NVIDIA_PROC", ""))


def _container_runtime(sections: Mapping[str, str]) -> str | None:
    if version := _version(sections.get("DOCKER", "")):
        return f"docker {version}"
    if version := _version(sections.get("CONTAINERD", "")):
        return f"containerd {version}"
    return None


def parse_software(sections: Mapping[str, str]) -> dict[str, str | None]:
    """The version of each component in the inventory's ``software`` section; None when not installed."""
    packages = _packages(sections.get("PACKAGES", ""))
    ldconfig = sections.get("LDCONFIG", "")
    ofed = sections.get("OFED", "").splitlines()
    return {
        "os": _os_name(sections.get("OS_RELEASE", "")),
        "kernel": sections.get("KERNEL") or None,
        "gpuDriver": _nvidia_driver(sections),
        "cuda": _cuda(sections),
        "nccl": _header_version(sections.get("NCCL_H", ""), "NCCL", ("MAJOR", "MINOR", "PATCH"))
        or _package_version(packages, r"libnccl2?")
        or _soname_version(ldconfig, "libnccl"),
        "cudnn": _header_version(sections.get("CUDNN_H", ""), "CUDNN", ("MAJOR", "MINOR", "PATCHLEVEL"))
        or _package_version(packages, r"libcudnn\d*(-cuda-\d+)?", r"libcudnn.*")
        or _soname_version(ldconfig, "libcudnn"),
        "amdgpuDriver": _version(sections.get("AMDGPU_VERSION", "")),
        "rocm": _version(sections.get("ROCM_VERSION", ""))
        or gpus.parse_amd_smi_versions(sections.get("AMD_SMI_VERSION", "")).get("ROCm"),
        "hip": _version(sections.get("HIP", "")),
        "rccl": _package_version(packages, r"rccl") or _soname_version(ldconfig, "librccl"),
        "ofed": ofed[0].strip().rstrip(":") if ofed and ofed[0].strip() else None,
        "rdmaCore": _package_version(packages, r"rdma-core"),
        "containerRuntime": _container_runtime(sections),
        "nvidiaContainerToolkit": _version(sections.get("NVIDIA_CTK", ""))
        or _package_version(packages, r"nvidia-container-toolkit"),
        "amdContainerToolkit": _version(sections.get("AMD_CTK", ""))
        or _package_version(packages, r"amd-container-toolkit"),
        "fabricManager": _version(sections.get("FABRIC_MANAGER", ""))
        or _package_version(packages, r"nvidia-fabric-?manager.*"),
        "dcgm": _version(sections.get("DCGM", "")) or _package_version(packages, r"datacenter-gpu-manager.*"),
    }


def _gpus(sections: Mapping[str, str]) -> list[gpus.GpuDevice]:
    amd: list[gpus.GpuDevice] = []
    if text := sections.get("AMD_SMI_STATIC"):
        try:
            amd = gpus.parse_amd_smi_gpus(gpus.parse_amd_smi_json(text))
        except ValueError:
            amd = []
    if not amd:
        amd = gpus.parse_rocm_smi_gpus(sections.get("ROCM_SMI", ""))
    nvidia = gpus.parse_nvidia_smi_csv(sections.get("NVIDIA_GPUS", ""))
    return gpus.merge_gpu_devices(gpus.parse_lspci_gpus(sections.get("LSPCI", "")), nvidia, amd)


def _warnings(found: list[gpus.GpuDevice], software: Mapping[str, str | None]) -> list[str]:
    warnings = []
    vendors = {device.vendor for device in found}
    if "nvidia" in vendors and not software.get("gpuDriver"):
        warnings.append("NVIDIA GPUs found but no NVIDIA driver answered")
    if "amd" in vendors and not (software.get("amdgpuDriver") or software.get("rocm")):
        warnings.append("AMD GPUs found but neither the amdgpu driver nor ROCm answered")
    if missing := sum(1 for device in found if device.vram_mib is None):
        warnings.append(f"{missing} GPU(s) seen only on the PCI bus; their driver did not report them")
    return warnings


def _short_hostname(name: str) -> str:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return name.split(".")[0]
    return name


def parse_host_facts(target: str, sections: Mapping[str, str]) -> HostFacts:
    """Everything the probe printed on *target*, as facts."""
    software = parse_software(sections)
    found = _gpus(sections)
    interfaces = _with_sysfs(
        parse_ip_addr(sections.get("IP_ADDR", "")), sections.get("NET_SYSFS", ""), sections.get("RDMA", "")
    )
    ssh_fields = sections.get("SSH_CONNECTION", "").split()
    return HostFacts(
        target=target,
        hostname=_short_hostname(sections.get("HOSTNAME") or target.rpartition("@")[2]),
        cpu=parse_lscpu(sections.get("LSCPU", "")),
        memory_gib=parse_meminfo(sections.get("MEMINFO", "")),
        gpus=tuple(found),
        interfaces=tuple(interfaces),
        default_routes=tuple(parse_ip_routes(sections.get("IP_ROUTE", ""))),
        lldp=tuple(parse_lldpctl(sections.get("LLDP", ""))),
        software=software,
        ssh_address=ssh_fields[2] if len(ssh_fields) >= 3 else None,
        bmc_address=parse_bmc_address(sections.get("BMC", "")),
        warnings=tuple(_warnings(found, software)),
    )

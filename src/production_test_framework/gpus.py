# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
GPU vendors, reading AMD GPUs through ``amd-smi --json`` on this machine or another one, and
parsers for what ``nvidia-smi``, ``amd-smi``, ``rocm-smi`` and ``lspci`` print about GPUs.
"""

import csv
import io
import json
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from .host import Host

__all__ = [
    "AMD",
    "GPU_VENDORS",
    "NVIDIA",
    "AmdSmiError",
    "GpuDevice",
    "GpuLink",
    "GpuVendor",
    "amd_smi_json",
    "amd_smi_number",
    "driver_version",
    "gpu_links",
    "merge_gpu_devices",
    "normalize_pci_address",
    "parse_amd_smi_gpus",
    "parse_amd_smi_driver",
    "parse_amd_smi_versions",
    "parse_amd_smi_json",
    "parse_amd_smi_topology",
    "parse_driver_versions",
    "parse_kmd_version",
    "parse_lspci_gpus",
    "parse_nvidia_smi_csv",
    "parse_nvidia_smi_driver",
    "parse_nvidia_smi_topology",
    "parse_rocm_smi_gpus",
    "smi_number",
]


@dataclass(frozen=True)
class GpuVendor:
    """A GPU vendor, and the command-line tool its driver installs."""

    name: str
    tool: str


NVIDIA = GpuVendor("NVIDIA", "nvidia-smi")
AMD = GpuVendor("AMD", "amd-smi")

#: In the order tried: a host can have a vendor's tool without its GPUs, so the first that lists GPUs wins.
GPU_VENDORS = (NVIDIA, AMD)


class AmdSmiError(Exception):
    """amd-smi failed, or printed no GPU list."""

    def __init__(self, command: str, reason: str):
        super().__init__(f"{command}: {reason}")
        self.command = command
        self.reason = reason


def parse_amd_smi_json(text: str) -> list[dict[str, Any]]:
    """
    amd-smi's ``--json`` output, one entry per GPU: amd-smi 26 wraps them in ``gpu_data``, older
    releases print the list itself, and either may print warnings first. Raises ValueError.
    """
    starts = [index for index in (text.find("["), text.find("{")) if index >= 0]
    if not starts:
        raise ValueError("no JSON in its output")
    data = json.loads(text[min(starts) :])
    entries = data.get("gpu_data") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("no GPU list in its JSON")
    return [entry for entry in entries if isinstance(entry, dict)]


def amd_smi_json(host: Host | None, *args: str, timeout: int = 30) -> list[dict[str, Any]]:
    """``amd-smi <args> --json`` on *host*, else this machine, one entry per GPU. Raises :class:`AmdSmiError`."""
    command = ["amd-smi", *args, "--json"]
    result = (host or Host()).run(command, timeout=timeout)
    if not result.success:
        raise AmdSmiError(shlex.join(command), result.stderr or result.stdout or f"exit status {result.returncode}")
    try:
        return parse_amd_smi_json(result.stdout)
    except ValueError as exc:
        raise AmdSmiError(shlex.join(command), str(exc)) from exc


def smi_number(value: Any) -> float | None:
    """
    A number as a tool such as nvidia-smi, amd-smi or nccl-tests prints one: ``{"value": 300, "unit":
    "W"}``, ``"300 W"``, ``"45.67"``, ``"1.5e+03"``, ``300``; None for ``[N/A]``, ``N/A`` or anything
    else that is not a number.
    """
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, int | float):
        return float(value)
    match = re.match(r"\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", str(value or ""))
    return float(match.group(1)) if match else None


#: The name :func:`smi_number` had when only amd-smi output used it.
amd_smi_number = smi_number


@dataclass(frozen=True)
class GpuDevice:
    """One GPU as a tool reported it. *vendor* is ``nvidia`` or ``amd``; unknown fields are None."""

    vendor: str
    model: str
    pci_bus_id: str | None = None
    vram_mib: int | None = None
    index: int | None = None


_PCI_ADDRESS = re.compile(r"^(?:([0-9a-fA-F]{1,8}):)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$")


def normalize_pci_address(address: str) -> str | None:
    """``0000:18:00.0`` for any spelling of a PCI address (nvidia-smi pads the domain to 8 digits)."""
    match = _PCI_ADDRESS.match(address.strip())
    if not match:
        return None
    domain, bus, device, function = match.groups()
    return f"{int(domain or '0', 16):04x}:{bus.lower()}:{device.lower()}.{function}"


def parse_driver_versions(version_text: str) -> dict[str, str]:
    """
    Pull the version fields out of ``nvidia-smi --version`` or a plain ``nvidia-smi`` header.
    """
    raw: dict[str, str] = {}
    for key, pattern in (
        ("nvidia-smi", r"NVIDIA-SMI version\s*:\s*(\S+)"),
        ("NVML", r"NVML version\s*:\s*(\S+)"),
        ("KMD", r"KMD version\s*:\s*(\S+)"),
        ("cuda_umd", r"CUDA UMD version\s*:\s*(\S+)"),
        ("driver_field", r"DRIVER version\s*:\s*(\S+)"),
        ("cuda_field", r"^\s*CUDA version\s*:\s*(\S+)"),
        ("driver_header", r"Driver Version:\s*(\S+)"),
        ("cuda_header", r"CUDA Version:\s*(\S+)"),
    ):
        if match := re.search(pattern, version_text, re.IGNORECASE | re.MULTILINE):
            value = match.group(1)

            if not value.lower().startswith("deprecated"):
                raw[key] = value

    found = {key: raw[key] for key in ("nvidia-smi", "NVML", "KMD") if key in raw}

    if driver := raw.get("driver_field") or raw.get("driver_header") or raw.get("KMD"):
        found["driver"] = driver
    if cuda := raw.get("cuda_umd") or raw.get("cuda_field") or raw.get("cuda_header"):
        found["CUDA"] = cuda
    return found


def parse_kmd_version(text: str) -> str | None:
    """The NVIDIA kernel module's version in ``/proc/driver/nvidia/version``."""
    match = re.search(r"NVRM version:.*?(\d+\.\d+(?:\.\d+)?)", text)
    return match.group(1) if match else None


def parse_amd_smi_versions(text: str) -> dict[str, str]:
    """The ``amd-smi`` and ``ROCm`` versions in ``amd-smi version``, leaving out those it prints as N/A."""
    found = {}
    for name, pattern in (("amd-smi", r"AMDSMI Tool:\s*([^\s|]+)"), ("ROCm", r"ROCm version:\s*([^\s|]+)")):
        if (match := re.search(pattern, text)) and match.group(1) != "N/A":
            found[name] = match.group(1)
    return found


def _int_or_none(value: Any) -> int | None:
    number = smi_number(value)
    return int(number) if number is not None else None


def parse_nvidia_smi_csv(text: str) -> list[GpuDevice]:
    """
    ``nvidia-smi --query-gpu=index,name,memory.total[,pci.bus_id] --format=csv,noheader[,nounits]``,
    one device per line; lines that are not CSV rows (errors, blank) are skipped.
    """
    devices = []
    for row in csv.reader(io.StringIO(text)):
        fields = [field.strip() for field in row]
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        bus_id = normalize_pci_address(fields[3]) if len(fields) > 3 else None
        devices.append(GpuDevice("nvidia", fields[1], bus_id, _int_or_none(fields[2]), int(fields[0])))
    return devices


def _vram_mib(value: Any) -> int | None:
    """amd-smi's VRAM size in MiB, or None when it is given in another unit."""
    if isinstance(value, dict) and str(value.get("unit", "MB")).upper() not in ("MB", "MIB"):
        return None
    return _int_or_none(value)


def _mapping(value: Any) -> dict[str, Any]:
    # amd-smi prints "N/A" in place of a section it cannot read.
    return value if isinstance(value, dict) else {}


def parse_amd_smi_gpus(entries: Iterable[dict[str, Any]]) -> list[GpuDevice]:
    """The devices in ``amd-smi static --asic --vram --bus --json``, as :func:`parse_amd_smi_json` returns it."""
    devices = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        asic, bus, vram = (_mapping(entry.get(key)) for key in ("asic", "bus", "vram"))
        index = entry.get("gpu")
        devices.append(
            GpuDevice(
                "amd",
                str(asic.get("market_name") or "AMD GPU"),
                normalize_pci_address(str(bus.get("bdf") or "")),
                _vram_mib(vram.get("size")),
                index if isinstance(index, int) else position,
            )
        )
    return devices


def parse_rocm_smi_gpus(text: str) -> list[GpuDevice]:
    """``rocm-smi --showproductname --showmeminfo vram --showbus --json``, for releases without amd-smi."""
    start = text.find("{")
    if start < 0:
        return []
    try:
        data = json.loads(text[start:])
    except json.JSONDecodeError:
        return []
    devices = []
    for card, fields in data.items():
        if not (isinstance(fields, dict) and (match := re.fullmatch(r"card(\d+)", card))):
            continue
        vram_bytes = _int_or_none(fields.get("VRAM Total Memory (B)"))
        devices.append(
            GpuDevice(
                "amd",
                str(fields.get("Card Series") or fields.get("Card SKU") or "AMD GPU"),
                normalize_pci_address(str(fields.get("PCI Bus") or "")),
                vram_bytes // (1024 * 1024) if vram_bytes is not None else None,
                int(match.group(1)),
            )
        )
    return devices


_GPU_PCI_CLASSES = {"0300", "0302", "0380", "1200"}
_GPU_PCI_VENDORS = {"10de": "nvidia", "1002": "amd"}
_LSPCI_LINE = re.compile(
    r"^(?P<address>\S+)\s+.*?\[(?P<cls>[0-9a-f]{4})\]:\s+(?P<name>.*?)\s+\[(?P<vendor>[0-9a-f]{4}):[0-9a-f]{4}\]",
    re.IGNORECASE,
)
_PCI_VENDOR_NAME = re.compile(r"^(NVIDIA Corporation|Advanced Micro Devices, Inc\. \[AMD/ATI\])\s+")


def parse_lspci_gpus(text: str) -> list[GpuDevice]:
    """NVIDIA and AMD display, 3D and accelerator devices in ``lspci -Dnn``, found with or without a driver."""
    devices = []
    for line in text.splitlines():
        match = _LSPCI_LINE.match(line.strip())
        if not match or match["cls"] not in _GPU_PCI_CLASSES:
            continue
        vendor = _GPU_PCI_VENDORS.get(match["vendor"].lower())
        if vendor:
            model = _PCI_VENDOR_NAME.sub("", match["name"])
            if marketing := re.search(r"\[([^\]]+)\]$", model):
                model = marketing.group(1)
            devices.append(GpuDevice(vendor, model, normalize_pci_address(match["address"])))
    return devices


def merge_gpu_devices(baseline: Iterable[GpuDevice], *reported: Iterable[GpuDevice]) -> list[GpuDevice]:
    """
    The GPUs a vendor tool *reported*, plus any *baseline* (``lspci``) device no tool reported,
    matched by PCI address; each vendor's devices keep the tool's order and are indexed from 0.
    """
    by_address: dict[str, GpuDevice] = {}
    unplaced: list[GpuDevice] = []
    for device in baseline:
        if device.pci_bus_id:
            by_address[device.pci_bus_id] = device
    for devices in reported:
        for device in devices:
            if device.pci_bus_id:
                by_address[device.pci_bus_id] = device
            else:
                unplaced.append(device)
    merged = sorted(by_address.values(), key=lambda d: (d.vendor, d.index is None, d.index or 0, d.pci_bus_id))
    merged += unplaced
    counters: dict[str, int] = {}
    result = []
    for device in merged:
        index = device.index if device.index is not None else counters.get(device.vendor, 0)
        counters[device.vendor] = max(counters.get(device.vendor, 0), index + 1)
        result.append(replace(device, index=index))
    return result


@dataclass(frozen=True)
class GpuLink:
    """
    The path from one GPU to another on the same host, by the code its vendor's tool gives it:
    ``NV<n>`` (NVLink), ``XGMI``, ``PIX``, ``PXB``, ``PHB``, ``NODE``, ``SYS`` or ``PCIE``.
    *hops* is amd-smi's hop count; None from nvidia-smi.
    """

    gpu: int
    peer: int
    link: str
    hops: int | None = None


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_GPU_LABEL = re.compile(r"^GPU(\d+)$")


def parse_nvidia_smi_topology(text: str) -> list[GpuLink]:
    """The GPU-to-GPU cells of ``nvidia-smi topo -m``'s matrix; NIC columns and the legend are skipped."""
    lines = [_ANSI.sub("", line) for line in text.splitlines()]
    start = next((i for i, line in enumerate(lines) if re.match(r"^\s*GPU0\t", line)), None)
    if start is None:
        return []
    header = lines[start].split("\t")
    if header[0].strip():
        header = ["", *header]
    columns = {i: int(m.group(1)) for i, cell in enumerate(header) if (m := _GPU_LABEL.match(cell.strip()))}
    links = []
    for line in lines[start + 1 :]:
        cells = line.split("\t")
        row = _GPU_LABEL.match(cells[0].strip())
        if row is None:
            continue
        for i, peer in columns.items():
            code = cells[i].strip() if i < len(cells) else ""
            if code and code != "X" and peer != int(row.group(1)):
                links.append(GpuLink(int(row.group(1)), peer, code))
    return links


def _amd_peer(key: Any) -> int | None:
    match = re.match(r"^gpu_?(\d+)$", str(key))
    return int(match.group(1)) if match else None


def parse_amd_smi_topology(entries: Iterable[dict[str, Any]]) -> list[GpuLink]:
    """
    The links in ``amd-smi topology --json``, as :func:`parse_amd_smi_json` returns it: a ``links``
    list per GPU (amd-smi 6.2 and later) or ``link_type`` and ``hops`` keyed by ``gpu_<n>`` (earlier).
    """
    links = []
    for entry in entries:
        gpu = entry.get("gpu")
        if not isinstance(gpu, int):
            continue
        if isinstance(entry.get("links"), list):
            pairs = [
                (link.get("gpu"), link.get("link_type"), link.get("num_hops"))
                for link in entry["links"]
                if isinstance(link, dict)
            ]
        else:
            hops = _mapping(entry.get("hops"))
            pairs = [(_amd_peer(key), code, hops.get(key)) for key, code in _mapping(entry.get("link_type")).items()]
        for peer, code, hop in pairs:
            code = str(code or "").strip().upper()
            if isinstance(peer, int) and peer != gpu and code and code not in ("SELF", "N/A"):
                links.append(GpuLink(gpu, peer, code, _int_or_none(hop)))
    return links


def gpu_links(host: Host | None, vendor: GpuVendor) -> list[GpuLink]:
    """
    The links between *vendor*'s GPUs on *host*, else this machine, from ``nvidia-smi topo -m`` or
    ``amd-smi topology``; empty when the tool fails or prints none, since a run can go on without them.
    """
    if vendor == NVIDIA:
        result = (host or Host()).run(["nvidia-smi", "topo", "-m"], timeout=30)
        return parse_nvidia_smi_topology(result.stdout) if result.success else []
    if vendor == AMD:
        try:
            return parse_amd_smi_topology(amd_smi_json(host, "topology"))
        except AmdSmiError:
            return []
    return []


def parse_nvidia_smi_driver(text: str) -> str | None:
    """The driver version in ``nvidia-smi --query-gpu=driver_version --format=csv,noheader``."""
    for line in text.splitlines():
        value = line.strip()
        if value and not value.strip("[]").upper().startswith("N/A"):
            return value
    return None


def parse_amd_smi_driver(entries: Iterable[dict[str, Any]]) -> str | None:
    """The amdgpu driver version in ``amd-smi static --driver --json``."""
    for entry in entries:
        driver = entry.get("driver")
        version = driver.get("version") if isinstance(driver, dict) else driver
        if isinstance(version, str) and version.strip() and version.strip().upper() != "N/A":
            return version.strip()
    return None


def driver_version(host: Host | None, vendor: GpuVendor) -> str | None:
    """
    The version of *vendor*'s GPU driver on *host*, else this machine; None when the tool fails or
    prints none, since a run can go on without it.
    """
    if vendor == NVIDIA:
        result = (host or Host()).run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=30)
        return parse_nvidia_smi_driver(result.stdout) if result.success else None
    if vendor == AMD:
        try:
            return parse_amd_smi_driver(amd_smi_json(host, "static", "--driver"))
        except AmdSmiError:
            return None
    return None

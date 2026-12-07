# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
GPU vendors, and reading AMD GPUs through ``amd-smi --json`` on this machine or another one.
"""

import json
import re
import shlex
from dataclasses import dataclass
from typing import Any

from .host import Host

__all__ = [
    "AMD",
    "GPU_VENDORS",
    "NVIDIA",
    "AmdSmiError",
    "GpuVendor",
    "amd_smi_json",
    "amd_smi_number",
    "parse_amd_smi_json",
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

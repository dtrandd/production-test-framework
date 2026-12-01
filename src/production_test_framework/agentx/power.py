# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Power readings on this host: per-GPU power from ``nvidia-smi`` or ``amd-smi``, which need no
privileges, and whole-server wall power from the BMC through ``ipmitool``, which needs root.
"""

import re
import shlex
import statistics
import threading
from dataclasses import dataclass, field

from ..helper import run_command
from ..host import Host
from ..vllm.server import AMD, NVIDIA, GpuVendor, amd_smi_number, parse_amd_smi_json

__all__ = [
    "AMD_GPU_LIMIT_COMMAND",
    "AMD_GPU_POWER_COMMAND",
    "GPU_POWER_COMMAND",
    "NEEDS_SUDO",
    "SERVER_POWER_COMMAND",
    "PowerReadingUnavailable",
    "PowerSampler",
    "PowerSummary",
    "SudoRequired",
    "amd_power_limits",
    "gpu_power_watts",
    "server_power_watts",
]

GPU_POWER_COMMAND = ("nvidia-smi", "--query-gpu=power.draw,power.limit", "--format=csv,noheader,nounits")
AMD_GPU_POWER_COMMAND = ("amd-smi", "metric", "--power", "--json")
AMD_GPU_LIMIT_COMMAND = ("amd-smi", "static", "--limit", "--json")
SERVER_POWER_COMMAND = ("sudo", "ipmitool", "dcmi", "power", "reading")

DEFAULT_SAMPLE_INTERVAL = 5.0

NEEDS_SUDO = "need sudo privileges"


class PowerReadingUnavailable(RuntimeError):
    """A reading could not be taken; :attr:`command` is what to run by hand instead."""

    def __init__(self, command: str, reason: str):
        super().__init__(f"{command}: {reason}")
        self.command = command
        self.reason = reason


class SudoRequired(PowerReadingUnavailable):
    """The reading needs root, and sudo would not run without a password."""


def _argv(command: tuple[str, ...], host: Host | None) -> list[str]:
    return host.argv(command) if host else list(command)


def gpu_power_watts(
    host: Host | None = None, vendor: GpuVendor = NVIDIA, amd_limits: dict[int, float | None] | None = None
) -> list[tuple[float, float | None]]:
    """
    ``(draw, limit)`` watts for each of *vendor*'s GPUs on *host*, else this machine; limit None if
    unknown. *amd_limits*, from :func:`amd_power_limits`, saves reading AMD's static caps again.
    """
    if vendor is AMD:
        return _amd_power_watts(host, amd_limits)
    command = shlex.join(GPU_POWER_COMMAND)
    result = run_command(_argv(GPU_POWER_COMMAND, host), timeout=15)
    if not result.success:
        raise PowerReadingUnavailable(command, result.stderr or f"exit status {result.returncode}")
    readings = []
    for line in result.stdout.splitlines():
        try:
            draw, limit = (float(value) for value in line.split(","))
        except ValueError:
            continue
        readings.append((draw, limit))
    if not readings:
        raise PowerReadingUnavailable(command, "reported no GPU power")
    return readings


def _amd_json(command: tuple[str, ...], host: Host | None) -> dict[int, dict]:
    """amd-smi's JSON for *command*, by GPU index."""
    result = run_command(_argv(command, host), timeout=15)
    if not result.success:
        raise PowerReadingUnavailable(shlex.join(command), result.stderr or f"exit status {result.returncode}")
    try:
        entries = parse_amd_smi_json(result.stdout)
    except ValueError as exc:
        raise PowerReadingUnavailable(shlex.join(command), str(exc)) from exc
    return {entry["gpu"]: entry for entry in entries if "gpu" in entry}


def _first_number(*values) -> float | None:
    """The first of *values* amd-smi reports as a number, skipping N/A."""
    return next((number for value in values if (number := amd_smi_number(value)) is not None), None)


def amd_power_limits(host: Host | None = None) -> dict[int, float | None]:
    """Each AMD GPU's power cap in watts, by index, from amd-smi; None where it reports none."""
    caps = {}
    for index, entry in _amd_json(AMD_GPU_LIMIT_COMMAND, host).items():
        limit = entry.get("limit") or {}
        ppt0 = limit.get("ppt0") or {}
        caps[index] = _first_number(ppt0.get("socket_power_limit"), limit.get("max_power"), limit.get("power_cap"))
    return caps


def _amd_power_watts(host: Host | None, limits: dict[int, float | None] | None) -> list[tuple[float, float | None]]:
    """Each AMD GPU's socket power, and its power cap, from amd-smi."""
    power = _amd_json(AMD_GPU_POWER_COMMAND, host)
    if limits is None:
        limits = amd_power_limits(host)
    readings = []
    for index, entry in sorted(power.items()):
        reading = entry.get("power") or {}
        draw = _first_number(reading.get("socket_power"), reading.get("average_socket_power"))
        if draw is not None:
            readings.append((draw, limits.get(index)))
    if not readings:
        raise PowerReadingUnavailable(shlex.join(AMD_GPU_POWER_COMMAND), "reported no GPU power")
    return readings


def server_power_watts(host: Host | None = None) -> float:
    """The BMC's instantaneous wall power for *host*, else this machine, through non-interactive sudo."""
    command = shlex.join(SERVER_POWER_COMMAND)
    sudo, *rest = SERVER_POWER_COMMAND
    result = run_command(_argv((sudo, "-n", *rest), host), timeout=30)
    if not result.success:
        reason = (result.stderr or f"exit status {result.returncode}").splitlines()[0]
        raise (SudoRequired if reason.startswith("sudo:") else PowerReadingUnavailable)(command, reason)
    match = re.search(r"Instantaneous power reading:\s*([\d.]+)\s*Watts", result.stdout)
    if match is None:
        raise PowerReadingUnavailable(command, "no instantaneous power reading in its output")
    return float(match.group(1))


@dataclass
class PowerSummary:
    """What a :class:`PowerSampler` saw; per-GPU figures are averaged across the GPUs."""

    samples: int = 0
    gpu_count: int = 0
    gpu_limit_w: float | None = None
    gpu_avg_w: float | None = None
    gpu_max_w: float | None = None
    server_avg_w: float | None = None
    server_max_w: float | None = None
    server_unavailable: str | None = None
    errors: list[str] = field(default_factory=list)


class PowerSampler:
    """
    Sample GPU power, and server power when *server* is set, every *interval* seconds, on
    *host*, else this machine. *server_unavailable* says why server power is not sampled, e.g.
    :data:`NEEDS_SUDO`.
    """

    def __init__(
        self,
        *,
        server: bool = False,
        server_unavailable: str | None = None,
        interval: float = DEFAULT_SAMPLE_INTERVAL,
        host: Host | None = None,
        vendor: GpuVendor = NVIDIA,
    ):
        self._server = server
        self._host = host
        self._vendor = vendor
        self._server_unavailable = server_unavailable
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu: list[float] = []
        self._limits: list[float] = []
        self._gpu_count = 0
        self._wall: list[float] = []
        self._samples = 0
        self._errors: dict[str, str] = {}
        self._amd_limits: dict[int, float | None] | None = None

    def _sample(self) -> None:
        self._samples += 1
        try:
            # The caps are static: read them once, not every interval.
            if self._vendor is AMD and self._amd_limits is None:
                self._amd_limits = amd_power_limits(self._host)
            readings = gpu_power_watts(self._host, self._vendor, self._amd_limits)
            self._gpu_count = len(readings)
            self._gpu.append(statistics.mean(draw for draw, _ in readings))
            self._limits = [limit for _, limit in readings if limit is not None]
        except PowerReadingUnavailable as exc:
            self._errors.setdefault("gpu", str(exc))
        if self._server:
            try:
                self._wall.append(server_power_watts(self._host))
            except PowerReadingUnavailable as exc:
                self._errors.setdefault("server", str(exc))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> PowerSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        return PowerSummary(
            samples=self._samples,
            gpu_count=self._gpu_count,
            gpu_limit_w=statistics.mean(self._limits) if self._limits else None,
            gpu_avg_w=statistics.mean(self._gpu) if self._gpu else None,
            gpu_max_w=max(self._gpu) if self._gpu else None,
            server_avg_w=statistics.mean(self._wall) if self._wall else None,
            server_max_w=max(self._wall) if self._wall else None,
            server_unavailable=self._server_unavailable,
            errors=list(self._errors.values()),
        )

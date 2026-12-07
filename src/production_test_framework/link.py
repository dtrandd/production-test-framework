# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
How well this machine reaches a remote host: ICMP packet loss and round trip from ``ping``, and how
long a fresh ssh connection takes. A test that drives a remote target can refuse to run over a link
too unstable for its results to describe the target.
"""

import math
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass

from .env_vars import EnvironmentVariable
from .helper import run_command
from .host import Host

__all__ = ["LINK_VARIABLES", "LinkLimits", "LinkQuality", "link_problem", "measure_link"]

PING_COUNT = 20
PING_INTERVAL = 0.2

MAX_LOSS = EnvironmentVariable(
    "LINK_MAX_LOSS_PCT",
    purpose="% of pings to a remote target that may be lost before the link is unstable",
    fallback="5",
)
MAX_RTT = EnvironmentVariable(
    "LINK_MAX_RTT_MS",
    purpose="average ping round trip to a remote target, in ms, above which the link is unstable",
    fallback="200",
)
MAX_SSH = EnvironmentVariable(
    "LINK_MAX_SSH_SECONDS",
    purpose="seconds a fresh ssh command to a remote target may take before the link is unstable",
    fallback="10",
)
LINK_VARIABLES = (MAX_LOSS, MAX_RTT, MAX_SSH)

_SENT = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")
_RTT = re.compile(r"= [\d.]+/([\d.]+)/([\d.]+)/[\d.]+ ms")


@dataclass(frozen=True)
class LinkLimits:
    """The worst link a test accepts: % packets lost, average round trip in ms, and ssh seconds."""

    loss_pct: float = float(MAX_LOSS.fallback)
    rtt_ms: float = float(MAX_RTT.fallback)
    ssh_seconds: float = float(MAX_SSH.fallback)

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] = os.environ) -> LinkLimits:
        """The limits, each from its variable in :data:`LINK_VARIABLES` when set; ValueError for a bad one."""
        values = []
        for variable in LINK_VARIABLES:
            raw = environ.get(variable.name, "").strip() or variable.fallback
            try:
                value = float(raw)
            except ValueError:
                value = math.nan
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{variable.name} must be a non-negative number, not {raw!r}")
            values.append(value)
        return cls(*values)


@dataclass(frozen=True)
class LinkQuality:
    """
    What :func:`measure_link` saw: pings sent and answered, their average and worst round trip in
    ms, and the seconds a fresh ssh command took, or why it failed.
    """

    host: str
    sent: int = 0
    received: int = 0
    rtt_avg_ms: float | None = None
    rtt_max_ms: float | None = None
    ssh_seconds: float | None = None
    ssh_error: str = ""

    @property
    def loss_pct(self) -> float | None:
        return 100 * (self.sent - self.received) / self.sent if self.sent else None

    def problems(self, limits: LinkLimits) -> list[str]:
        """What is over *limits*. No ping answered at all, with ssh working, reads as ICMP blocked: not a problem."""
        found = []
        icmp_blocked = self.received == 0 and not self.ssh_error
        if (loss := self.loss_pct) is not None and loss > limits.loss_pct and not icmp_blocked:
            found.append(f"{loss:.0f}% of {self.sent} pings lost (limit {limits.loss_pct:g}%)")
        if self.rtt_avg_ms is not None and self.rtt_avg_ms > limits.rtt_ms:
            found.append(f"{self.rtt_avg_ms:.0f} ms average round trip (limit {limits.rtt_ms:g} ms)")
        if self.ssh_error:
            found.append(f"ssh failed: {self.ssh_error}")
        elif self.ssh_seconds is not None and self.ssh_seconds > limits.ssh_seconds:
            found.append(f"a fresh ssh command took {self.ssh_seconds:.1f} s (limit {limits.ssh_seconds:g} s)")
        return found


def measure_link(host: Host, count: int = PING_COUNT, interval: float = PING_INTERVAL) -> LinkQuality:
    """Ping *host* *count* times from this machine, then time one ssh command over a new connection."""
    ping = run_command(
        ["ping", "-c", str(count), "-i", str(interval), "-W", "2", "-q", host.hostname],
        timeout=int(count * interval + 30),
    )
    sent = received = 0
    rtt_avg = rtt_max = None
    if match := _SENT.search(ping.stdout):
        sent, received = int(match.group(1)), int(match.group(2))
    if match := _RTT.search(ping.stdout):
        rtt_avg, rtt_max = float(match.group(1)), float(match.group(2))
    started = time.monotonic()
    # A new connection, not the shared one, so a slow link shows in the handshake.
    ssh = run_command(host.argv(["true"], shared_connection=False), timeout=60)
    seconds = time.monotonic() - started
    error = "" if ssh.success else (ssh.stderr.strip().splitlines() or [f"exit status {ssh.returncode}"])[-1]
    return LinkQuality(str(host), sent, received, rtt_avg, rtt_max, seconds, error)


def link_problem(host: Host, limits: LinkLimits | None = None) -> str | None:
    """Why the link to remote *host* is too unstable to test over, or None when it is fine or *host* is local."""
    if host.local:
        return None
    limits = limits or LinkLimits.from_environment()
    quality = measure_link(host)
    if not (problems := quality.problems(limits)):
        return None
    return (
        f"the network link from this machine to {host} is unstable: {'; '.join(problems)}. Results measured "
        "over it would describe the link, not the target. Run the test on the target itself, fix the link, "
        f"or raise the limit ({', '.join(variable.name for variable in LINK_VARIABLES)})."
    )

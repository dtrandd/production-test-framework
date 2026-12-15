# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The Mooncake FAST'25 traces (kvcache-ai/Mooncake, FAST25-release, Apache-2.0): an hour of
requests to Kimi, one JSON line each with its arrival ``timestamp`` (ms), ``input_length``,
``output_length`` and ``hash_ids``, the 512-token prefix blocks it shares with other requests.
They hold no text and no sessions.

:class:`MooncakeTrace` fetches one trace once, at a pinned commit, and checks its SHA-256.
:class:`MooncakeWorkload` replays it at its recorded timestamps with aiperf's ``mooncake_trace``
loader, which synthesizes prompts that share prefixes as the hash ids say, and scores the run as
AgentX's. :func:`trace_window` counts what a window of it replays on a server, and the share of
its prefix blocks a cache could hit.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "DEFAULT_MOONCAKE_HOME",
    "DEFAULT_MOONCAKE_TRACE",
    "MOONCAKE_COMMIT",
    "MOONCAKE_TRACES",
    "MooncakeInstallError",
    "MooncakeTrace",
    "MooncakeWorkload",
    "TraceWindow",
    "trace_window",
]

MOONCAKE_COMMIT = "7472d4eafd1d9d10fd0c73d67c1530576a4b3892"
TRACES_URL = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{MOONCAKE_COMMIT}/FAST25-release/traces"
#: Each trace's SHA-256 at :data:`MOONCAKE_COMMIT`
MOONCAKE_TRACES = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    "synthetic": "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131",
}
DEFAULT_MOONCAKE_TRACE = "conversation"
DEFAULT_MOONCAKE_HOME = Path("~/.cache/mooncake-trace").expanduser()


class MooncakeInstallError(TraceInstallError):
    """The trace could not be fetched or did not match its checksum."""


@dataclass(frozen=True)
class MooncakeTrace:
    """One of the traces under *root*: downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_MOONCAKE_HOME
    name: str = DEFAULT_MOONCAKE_TRACE

    def __post_init__(self) -> None:
        if self.name not in MOONCAKE_TRACES:
            raise ValueError(f"Mooncake has no {self.name!r} trace; it has {', '.join(MOONCAKE_TRACES)}")

    @property
    def file_name(self) -> str:
        return f"{self.name}_trace.jsonl"

    @property
    def url(self) -> str:
        return f"{TRACES_URL}/{self.file_name}"

    @property
    def sha256(self) -> str:
        return MOONCAKE_TRACES[self.name]

    @property
    def path(self) -> Path:
        return self.root / MOONCAKE_COMMIT[:12] / self.name / self.file_name

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, self.sha256)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the trace, and check its SHA-256. Returns False when
        already installed. Raises :class:`MooncakeInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(self.path)
        try:
            fetch_verified(
                partial, self.url, self.sha256, source, label=f"Mooncake {self.name} trace", error=MooncakeInstallError
            )
            partial.replace(self.path)
        finally:
            partial.unlink(missing_ok=True)
        mark_installed(self.path, self.sha256, commit=MOONCAKE_COMMIT, trace=self.name)
        return True


@dataclass
class TraceWindow:
    """
    The requests of a trace that arrive in a window, and those of them a server takes; and of the
    prefix blocks those send, how many an unbounded prefix cache would hit.
    """

    requests: int = 0
    replayed: int = 0
    span_s: float = 0.0
    hit_blocks: int = 0
    total_blocks: int = 0

    @property
    def prefix_hit_rate(self) -> float | None:
        return self.hit_blocks / self.total_blocks if self.total_blocks else None


def trace_window(trace: Path, start_ms: int = 0, end_ms: int | None = None, max_isl: int | None = None) -> TraceWindow:
    """
    Count the requests of *trace* that arrive from *start_ms* to *end_ms*, inclusive, and those of
    them with ``input_length`` at most *max_isl*, the ones aiperf replays. *span_s* is when the
    last request of the trace arrives. A replayed request hits the blocks its prompt starts with that
    an earlier replayed request sent, as aiperf counts its theoretical prefix cache hits for the
    traces it can. Raises OSError or ValueError for an unreadable trace.
    """
    window = TraceWindow()
    seen: set[int] = set()
    with trace.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            request = json.loads(line)
            timestamp = int(request["timestamp"])
            window.span_s = max(window.span_s, timestamp / 1000)
            if timestamp < start_ms or (end_ms is not None and timestamp > end_ms):
                continue
            window.requests += 1
            if max_isl is not None and int(request["input_length"]) > max_isl:
                continue
            window.replayed += 1
            blocks = request.get("hash_ids") or []
            window.total_blocks += len(blocks)
            for block in blocks:
                if block not in seen:
                    break
                window.hit_blocks += 1
            seen.update(blocks)
    return window


class MooncakeWorkload(AgentxWorkload):
    """
    A Mooncake trace replayed and scored as an AgentX run: *aiperf_options* name it as
    ``input_file`` with ``custom_dataset_type: mooncake_trace`` and no scenario.
    """

    workload_name = "Mooncake"
    has_sessions = False
    prefix_block_tokens = 512

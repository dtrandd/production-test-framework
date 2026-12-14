# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
The latency of whole sessions in an agentic replay: how long each replayed session took from its
first call being issued to its last answer, and how many calls it made. A session is what a user
of the agent waits on, so its duration is the replay's user-facing latency, beside each call's.
"""

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .charts import percentile_figure
from .formatting import format_cell, format_number

__all__ = [
    "SESSION_PERCENTILES",
    "SessionLatency",
    "aiperf_session_latency",
    "percentile",
    "session_figure",
    "session_rows",
]

#: (label, quantile) of the session statistics reported, after the mean.
SESSION_PERCENTILES = (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """The *quantile* (0-1) of *values*, interpolated between the two nearest, or None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _stats(values: Sequence[float]) -> list[tuple[str, float]]:
    if not values:
        return []
    found = [("mean", sum(values) / len(values))]
    return found + [(label, value) for label, q in SESSION_PERCENTILES if (value := percentile(values, q)) is not None]


@dataclass
class SessionLatency:
    """The replayed sessions that finished: each one's duration in seconds and its calls, and how many did not."""

    durations: list[float] = field(default_factory=list)
    calls: list[int] = field(default_factory=list)
    unfinished: int = 0

    @property
    def sessions(self) -> int:
        return len(self.durations)


def session_rows(latency: SessionLatency) -> list[list[str]]:
    """``[measure, value, unit]`` rows: the session counts, then the duration and calls statistics."""
    rows = [
        ["sessions finished", format_cell(latency.sessions), "sessions"],
        ["sessions unfinished", format_cell(latency.unfinished), "sessions"],
    ]
    families = (("session duration", "s", latency.durations), ("calls per session", "calls", latency.calls))
    for name, unit, values in families:
        rows += [[f"{name} {label}", format_number(value, ",.1f"), unit] for label, value in _stats(values)]
    return rows


def session_figure(latency: SessionLatency) -> str:
    """The session duration and calls per session as percentile bars, or "" with too few sessions."""
    return percentile_figure(
        [
            ("Session duration", "first call issued to last answer", "s", _stats(latency.durations)),
            ("Calls per session", "model calls each session made", "calls", _stats(latency.calls)),
        ]
    )


def aiperf_session_latency(profile_export: Path) -> SessionLatency | None:
    """
    The sessions of an aiperf ``profile_export.jsonl``, or None when it is missing or unreadable.
    Each replay of a conversation is one session (its ``x_correlation_id``); warmup requests are
    left out. A session finished when it made as many calls as the longest replay of its
    conversation and none of its calls was cancelled; the others were cut off by the end of the run.
    """
    calls: dict[str, list[dict]] = defaultdict(list)
    try:
        with profile_export.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.strip():
                    continue
                meta = json.loads(line).get("metadata") or {}
                if meta.get("benchmark_phase") == "warmup" or not meta.get("x_correlation_id"):
                    continue
                calls[str(meta["x_correlation_id"])].append(meta)
    except OSError, ValueError, AttributeError:
        return None
    if not calls:
        return None
    longest: dict[str, int] = defaultdict(int)
    for session in calls.values():
        conversation = str(session[0].get("conversation_id"))
        longest[conversation] = max(longest[conversation], len(session))
    latency = SessionLatency()
    for session in calls.values():
        starts = [
            m["credit_issued_ns"] if m.get("credit_issued_ns") is not None else m.get("request_start_ns")
            for m in session
        ]
        ends = [m.get("request_end_ns") for m in session]
        cut = len(session) < longest[str(session[0].get("conversation_id"))]
        if cut or any(m.get("was_cancelled") for m in session) or None in starts or None in ends:
            latency.unfinished += 1
            continue
        latency.durations.append((max(ends) - min(starts)) / 1e9)
        latency.calls.append(len(session))
    return latency

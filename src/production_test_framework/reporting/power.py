# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report the power, GPU activity and vLLM KV cache use a
:class:`~production_test_framework.agentx.power.PowerSampler` measured during a run.
"""

import statistics
from collections.abc import Callable, Iterable

from ..agentx.power import GpuReading, GpuSample, PowerSummary
from .charts import timeline_figure
from .formatting import format_cell

__all__ = ["gpu_activity_figure", "kv_cache_figure", "power_summary_rows", "report_power"]

#: Caption under the GPU activity figure: what busy does and does not mean.
BUSY_CAPTION = (
    "Busy is the share of each sample period a GPU ran any kernel, as nvidia-smi (utilization.gpu) or "
    "amd-smi (gfx_activity) report it; it can read near 100% well short of the GPU's capacity, so read "
    "it with the power drawn. Memory busy is the share of the period its memory was read or written."
)

#: Caption under the KV cache figure when it has a transfer panel.
TRANSFER_RATE_CAPTION = (
    "Transfer rate is the KV cache each decode worker pulled from the prefill workers over NIXL in each "
    "sample period, from vLLM's metrics; workers that moved none are left out."
)

Lines = list[tuple[str, list[tuple[float, float]]]]


def power_summary_rows(power: PowerSummary) -> list[list[str]]:
    """What a power sampler measured during the run, as (measure, value, unit) rows."""
    not_measured = "not measured"
    no_server = power.server_unavailable or not_measured
    return [
        ["samples", format_cell(power.samples), ""],
        ["GPUs sampled", format_cell(power.gpu_count), ""],
        ["GPU power limit", format_cell(power.gpu_limit_w), "W/GPU"],
        ["GPU power mean", format_cell(power.gpu_avg_w) if power.gpu_avg_w is not None else not_measured, "W/GPU"],
        ["GPU power max", format_cell(power.gpu_max_w) if power.gpu_max_w is not None else not_measured, "W/GPU"],
        ["GPU busy mean", _percent(power.gpu_busy_avg_pct, not_measured), "%"],
        ["GPU busy max", _percent(power.gpu_busy_max_pct, not_measured), "%"],
        ["GPU memory busy mean", _percent(power.gpu_memory_busy_avg_pct, not_measured), "%"],
        [
            "server wall power mean",
            format_cell(power.server_avg_w) if power.server_avg_w is not None else no_server,
            "W",
        ],
        [
            "server wall power max",
            format_cell(power.server_max_w) if power.server_max_w is not None else no_server,
            "W",
        ],
    ]


def _percent(value: float | None, missing: str) -> str:
    return f"{value:.1f}" if value is not None else missing


def _series(samples: Iterable[tuple[float, list[tuple[str, float | None]]]], mean_label: str) -> Lines:
    """Each label's ``(seconds, value)`` points, then their mean's; [] when no sample has a value."""
    per_label: dict[str, list[tuple[float, float]]] = {}
    mean = []
    for seconds, values in samples:
        present = [(label, v) for label, v in values if v is not None]
        for label, v in present:
            per_label.setdefault(label, []).append((seconds, v))
        if present:
            mean.append((seconds, statistics.mean(v for _, v in present)))
    return [*per_label.items(), (mean_label, mean)] if mean else []


def _lines(timeline: list[GpuSample], value: Callable[[GpuReading], float | None]) -> Lines:
    """Each GPU's ``(seconds, value)`` points, then their mean's; [] when no sample has a value."""
    return _series(
        ((s.seconds, [(f"GPU {gpu.index}", value(gpu)) for gpu in s.gpus]) for s in timeline), "mean of the GPUs"
    )


def _usage_lines(timeline: list[GpuSample]) -> Lines:
    return _series(
        ((s.seconds, [(w.endpoint, w.kv_cache_usage_pct) for w in s.workers]) for s in timeline), "mean of the workers"
    )


def _transfer_rate_lines(timeline: list[GpuSample]) -> Lines:
    """GB/s each worker pulled between samples; workers that never moved any are left out."""
    last: dict[str, tuple[float, float]] = {}
    rates: list[tuple[float, list[tuple[str, float | None]]]] = []
    moved: set[str] = set()
    for sample in timeline:
        values: list[tuple[str, float | None]] = []
        for worker in sample.workers:
            if worker.kv_bytes_transferred is None:
                continue
            before = last.get(worker.endpoint)
            last[worker.endpoint] = (sample.seconds, worker.kv_bytes_transferred)
            # A drop in the running total means the worker restarted: start again from it.
            if before is None or sample.seconds <= before[0] or worker.kv_bytes_transferred < before[1]:
                continue
            delta = worker.kv_bytes_transferred - before[1]
            if delta:
                moved.add(worker.endpoint)
            values.append((worker.endpoint, delta / (sample.seconds - before[0]) / 1e9))
        rates.append((sample.seconds, values))
    kept = [(seconds, [(name, v) for name, v in values if name in moved]) for seconds, values in rates]
    return _series(kept, "mean of the workers") if moved else []


def gpu_activity_figure(power: PowerSummary) -> str:
    """Busy, memory busy and power of each GPU over the run, or "" with fewer than two samples."""

    def busy(gpu: GpuReading) -> float | None:
        return gpu.busy_pct

    def memory_busy(gpu: GpuReading) -> float | None:
        return gpu.memory_busy_pct

    def watts(gpu: GpuReading) -> float | None:
        return gpu.power_w

    return timeline_figure(
        [
            ("GPU busy", "%", _lines(power.timeline, busy), 100.0),
            ("GPU memory busy", "%", _lines(power.timeline, memory_busy), 100.0),
            ("GPU power", "W", _lines(power.timeline, watts), power.gpu_limit_w or 0.0),
        ]
    )


def kv_cache_figure(power: PowerSummary) -> str:
    """Each vLLM worker's KV cache usage and NIXL transfer rate over the run, or "" without two samples."""
    return timeline_figure(
        [
            ("KV cache usage", "%", _usage_lines(power.timeline), 100.0),
            ("KV transfer rate", "GB/s", _transfer_rate_lines(power.timeline), 0.0),
        ],
        legend=("each vLLM worker", "mean of the workers"),
    )


def report_power(reporter, power: PowerSummary | None) -> None:
    """
    The "Measured power" table, the GPU activity and vLLM KV cache use over the run, and why any
    reading was unavailable; nothing without *power*.
    """
    if power is None:
        return
    reporter.table(["measure", "value", "unit"], power_summary_rows(power), title="Measured power", left={2})
    if figure := gpu_activity_figure(power):
        reporter.figure(figure, title="GPU activity")
        reporter.note(BUSY_CAPTION)
    if figure := kv_cache_figure(power):
        reporter.figure(figure, title="vLLM KV cache")
        if _transfer_rate_lines(power.timeline):
            reporter.note(TRANSFER_RATE_CAPTION)
    for error in power.errors:
        reporter.note(f"Power reading unavailable: {error}")

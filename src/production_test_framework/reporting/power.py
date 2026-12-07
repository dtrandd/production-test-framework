# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report the power and GPU activity a :class:`~production_test_framework.agentx.power.PowerSampler`
measured during a run.
"""

import statistics

from ..agentx.power import GpuReading, GpuSample, PowerSummary
from .charts import timeline_figure
from .formatting import format_cell

__all__ = ["gpu_activity_figure", "power_summary_rows", "report_power"]

#: Caption under the GPU activity figure: what busy does and does not mean.
BUSY_CAPTION = (
    "Busy is the share of each sample period a GPU ran any kernel, as nvidia-smi (utilization.gpu) or "
    "amd-smi (gfx_activity) report it; it can read near 100% well short of the GPU's capacity, so read "
    "it with the power drawn. Memory busy is the share of the period its memory was read or written."
)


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


def _lines(timeline: list[GpuSample], value) -> list[tuple[str, list[tuple[float, float]]]]:
    """Each GPU's ``(seconds, value)`` points, then their mean's; [] when no sample has a value."""
    per_gpu: dict[int, list[tuple[float, float]]] = {}
    mean = []
    for sample in timeline:
        present = [(gpu.index, v) for gpu in sample.gpus if (v := value(gpu)) is not None]
        for index, v in present:
            per_gpu.setdefault(index, []).append((sample.seconds, v))
        if present:
            mean.append((sample.seconds, statistics.mean(v for _, v in present)))
    if not mean:
        return []
    return [*((f"GPU {index}", points) for index, points in sorted(per_gpu.items())), ("mean of the GPUs", mean)]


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


def report_power(reporter, power: PowerSummary | None) -> None:
    """
    The "Measured power" table, the GPU activity over the run, and why any reading was
    unavailable; nothing without *power*.
    """
    if power is None:
        return
    reporter.table(["measure", "value", "unit"], power_summary_rows(power), title="Measured power", left={2})
    if figure := gpu_activity_figure(power):
        reporter.figure(figure, title="GPU activity")
        reporter.note(BUSY_CAPTION)
    for error in power.errors:
        reporter.note(f"Power reading unavailable: {error}")

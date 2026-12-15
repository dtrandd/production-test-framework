# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report each vLLM worker's KV cache usage, where its prompt tokens came from and its preemptions,
and NIXL KV cache transfers during a run.
"""

from collections.abc import Mapping, Sequence

from ..agentx.server_metrics import WorkerKvStats

__all__ = ["kv_cache_usage_rows", "kv_transfer_rows", "report_kv_cache"]

USAGE_TITLE = "vLLM KV cache usage"
USAGE_CAPTION = (
    "Each worker's prompt tokens, by where their KV cache came from: its own prefix cache (cached), a "
    "prefill worker over NIXL (transferred), or its own prefill (computed). A preemption evicts a "
    "running request's KV cache for lack of room, so it is recomputed."
)
TRANSFER_TITLE = "KV cache transfers (NIXL)"

TRANSFER_CAPTION = (
    "vLLM counts each transfer on the decode worker that pulls a request's KV cache from a prefill "
    "worker. Transfers overlap, so their summed time can exceed the run; GB/s per transfer is the data "
    "moved over that summed time."
)


def _pct(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _name(endpoint: str, roles: Mapping[str, str]) -> list[str]:
    """The worker's cells: its role first when *roles* gives any, then its endpoint."""
    return [roles.get(endpoint, "-"), endpoint] if roles else [endpoint]


def kv_cache_usage_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> list[list[str]]:
    """
    ``([role,] worker, mean, p90, max)`` % of each worker's KV cache pool in use, then its prefix
    tokens cached, transferred and computed %, and its preemptions.
    """
    return [
        [
            *_name(worker.endpoint, roles or {}),
            _pct(worker.usage_avg_pct),
            _pct(worker.usage_p90_pct),
            _pct(worker.usage_max_pct),
            _pct(worker.cached_pct),
            _pct(worker.transferred_pct),
            _pct(worker.computed_pct),
            str(worker.preemptions),
        ]
        for worker in stats
        if worker.usage_avg_pct is not None
    ]


def _transfer_row(name: list[str], transfers: int, sent: float, seconds: float, failed: int) -> list[str]:
    rate = f"{sent / seconds / 1e9:.1f}" if seconds > 0 else "-"
    return [*name, str(transfers), f"{sent / 1e9:.1f}", f"{seconds:.1f}", rate, str(failed)]


def kv_transfer_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> list[list[str]]:
    """The workers that made a NIXL transfer, then all of them together; [] when none did."""
    moving = [worker for worker in stats if worker.transfers or worker.failed_transfers]
    if not moving:
        return []
    rows = [
        _transfer_row(
            _name(w.endpoint, roles or {}), w.transfers, w.bytes_transferred, w.transfer_seconds, w.failed_transfers
        )
        for w in moving
    ]
    if len(moving) > 1:
        rows.append(
            _transfer_row(
                ["", "all workers"] if roles else ["all workers"],
                sum(w.transfers for w in moving),
                sum(w.bytes_transferred for w in moving),
                sum(w.transfer_seconds for w in moving),
                sum(w.failed_transfers for w in moving),
            )
        )
    return rows


def report_kv_cache(reporter, stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> None:
    """
    The KV cache usage table, and the transfer table for a disaggregated run; nothing without *stats*.
    *roles* maps a worker's ``host:port`` to its role (prefill or decode), shown in its own column
    when the run is disaggregated.
    """
    if roles and not {"prefill", "decode"} & set(roles.values()):
        roles = None
    worker = ["role", "worker"] if roles else ["worker"]
    if usage := kv_cache_usage_rows(stats, roles):
        reporter.table(
            [*worker, "mean %", "p90 %", "max %", "cached %", "transferred %", "computed %", "preemptions"],
            usage,
            title=USAGE_TITLE,
        )
        reporter.note(USAGE_CAPTION)
    if transfers := kv_transfer_rows(stats, roles):
        reporter.table(
            [*worker, "transfers", "GB moved", "summed transfer time (s)", "GB/s per transfer", "failed"],
            transfers,
            title=TRANSFER_TITLE,
        )
        reporter.note(TRANSFER_CAPTION)

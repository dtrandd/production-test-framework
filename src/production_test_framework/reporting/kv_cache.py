# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report each vLLM worker's KV cache usage, where its prompt tokens came from and its preemptions,
NIXL KV cache transfers, and the Mooncake store the workers share if any, during a run.
"""

from collections.abc import Mapping, Sequence

from ..agentx.server_metrics import MooncakeStoreStats, WorkerKvStats
from .formatting import format_number

__all__ = [
    "handoff_rows",
    "hit_rate_rows",
    "kv_cache_usage_rows",
    "kv_transfer_rows",
    "mooncake_store_rows",
    "report_kv_cache",
    "worker_roles",
]

USAGE_TITLE = "vLLM KV cache usage"
USAGE_CAPTION = (
    "Each worker's prompt tokens, by where their KV cache came from: its own prefix cache (cached), its KV "
    "connector (transferred: from a prefill worker on decode, from the Mooncake store, if any, elsewhere), or "
    "its own prefill (computed). A preemption evicts a running request's KV cache for lack of room, so it is "
    "recomputed."
)
TRANSFER_TITLE = "KV cache transfers (NIXL)"

TRANSFER_CAPTION = (
    "vLLM counts each transfer on the decode worker that pulls a request's KV cache from a prefill "
    "worker. Transfers overlap, so their summed time can exceed the run; GB/s per transfer is the data "
    "moved over that summed time."
)

HIT_RATE_TITLE = "KV cache hit rate by role"
HIT_RATE_CAPTION = (
    "Shares of each role's prompt tokens. The store hit rate is the share of the tokens a prefill worker did "
    "not have in its own prefix cache that the Mooncake store had. On decode the KV cache comes from prefill, "
    "so it is the P to D handoff and not a cache hit."
)

HANDOFF_TITLE = "P to D handoff"
HANDOFF_CAPTION = (
    "The KV cache decode workers pulled from prefill workers over NIXL, apart from what prefill loaded from "
    "the Mooncake store."
)

STORE_TITLE = "Mooncake store"
STORE_CAPTION = (
    "From the store's master; counts are what the run added. vLLM asks the store whether a block exists before "
    "it gets it, so the master's get hit rate stays near 100% and does not say how often prompts hit: the store "
    "hit rate by role does. Writes not finished were dropped, or were still in flight when the run ended. "
    "GB/s is over the summed time of loads or saves that may overlap. The workers' loads and saves leave out "
    "each worker's first, which starts the count."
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


def worker_roles(stats: Sequence[WorkerKvStats], roles: Mapping[str, str] | None = None) -> dict[str, str]:
    """
    Each worker's role: *roles*', else, in a run with transfers, decode for a worker that pulled
    any and prefill for the rest. Empty for an aggregated run.
    """
    known = {endpoint: role for endpoint, role in (roles or {}).items() if role in ("prefill", "decode")}
    if not any(worker.transfers for worker in stats):
        return known
    return {w.endpoint: known.get(w.endpoint) or ("decode" if w.transfers else "prefill") for w in stats}


def _share(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}" if whole > 0 else "-"


def hit_rate_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str], store: bool) -> list[list[str]]:
    """``(role, prompt tokens, prefix cache, store hit rate, P to D handoff, computed)`` for each role in *roles*."""
    rows = []
    for role in dict.fromkeys(roles[w.endpoint] for w in stats if w.endpoint in roles):
        workers = [w for w in stats if roles.get(w.endpoint) == role]
        cached, transferred, computed = (
            sum(getattr(w, name) for w in workers)
            for name in ("cached_tokens", "transferred_tokens", "computed_tokens")
        )
        total = cached + transferred + computed
        decode = role == "decode"
        if decode:
            hit = "-"
        else:
            hit = _share(transferred, transferred + computed) if store else "no store"
        rows.append(
            [
                role,
                format_number(total, ",.0f"),
                _share(cached, total),
                hit,
                _share(transferred, total) if decode else "-",
                _share(computed, total),
            ]
        )
    return rows


def handoff_rows(stats: Sequence[WorkerKvStats], roles: Mapping[str, str]) -> list[list[str]]:
    """The decode workers' pulls from prefill as ``(measure, value, unit)``; [] when there were none."""
    decode = [w for w in stats if roles.get(w.endpoint) == "decode"]
    transfers = sum(w.transfers for w in decode)
    if not transfers:
        return []
    moved, seconds = sum(w.bytes_transferred for w in decode), sum(w.transfer_seconds for w in decode)
    handed = sum(w.transferred_tokens for w in decode)
    total = handed + sum(w.cached_tokens + w.computed_tokens for w in decode)
    return [
        ["transfers", f"{transfers:,}", ""],
        ["failed transfers", f"{sum(w.failed_transfers for w in decode):,}", ""],
        ["prompt tokens handed off", format_number(handed, ",.0f"), "tokens"],
        ["share of decode's prompt tokens", _share(handed, total), "%"],
        ["data moved", f"{moved / 1e9:,.1f}", "GB"],
        ["data per transfer, mean", f"{moved / transfers / 1e9:.2f}", "GB"],
        ["time per transfer, mean", f"{1000 * seconds / transfers:,.1f}", "ms"],
        ["rate per transfer", f"{moved / seconds / 1e9:.2f}" if seconds > 0 else "-", "GB/s"],
    ]


def mooncake_store_rows(store: MooncakeStoreStats, stats: Sequence[WorkerKvStats] = ()) -> list[list[str]]:
    """*store*'s figures, then what *stats*' workers loaded and saved, as ``(measure, value, unit)``."""

    def count(value: float | None) -> str:
        return "-" if value is None else format_number(value, ",.0f")

    def gigabytes(value: float | None) -> str:
        return "-" if value is None else f"{value / 1e9:,.1f}"

    def used(value: float | None) -> str:
        return "-" if value is None else _share(value, store.capacity_bytes or 0)

    rows = [
        ["capacity", gigabytes(store.capacity_bytes), "GB"],
        ["allocated, mean", gigabytes(store.allocated_avg_bytes), "GB"],
        ["allocated, max", gigabytes(store.allocated_max_bytes), "GB"],
        ["used, mean", used(store.allocated_avg_bytes), "%"],
        ["used, max", used(store.allocated_max_bytes), "%"],
        ["keys, mean", count(store.keys_avg), "keys"],
        ["keys, max", count(store.keys_max), "keys"],
        ["keys evicted", count(store.evicted_keys), "keys"],
        ["gets", count(store.gets), "keys"],
        ["gets found", count(store.valid_gets), "keys"],
        ["get hit rate (master)", _pct(None if store.get_hit_rate is None else 100 * store.get_hit_rate), "%"],
        ["writes started", count(store.puts_started), "keys"],
        ["writes finished", count(store.puts_ended), "keys"],
        ["writes not finished", count(store.puts_unfinished), "keys"],
    ]
    for name, moved, seconds, failed in (
        ("loaded by workers", "store_loaded_bytes", "store_load_seconds", "store_failed_loads"),
        ("saved by workers", "store_saved_bytes", "store_save_seconds", "store_failed_saves"),
    ):
        total, spent = sum(getattr(w, moved) for w in stats), sum(getattr(w, seconds) for w in stats)
        if spent > 0:
            rows += [[name, f"{total / 1e9:,.1f}", "GB"], [f"{name}, rate", f"{total / spent / 1e9:.2f}", "GB/s"]]
        if failures := sum(getattr(w, failed) for w in stats):
            rows.append([f"{name}, failed", f"at least {failures:,}", "operations"])
    return rows


def report_kv_cache(
    reporter,
    stats: Sequence[WorkerKvStats],
    roles: Mapping[str, str] | None = None,
    store: MooncakeStoreStats | None = None,
) -> None:
    """
    The KV cache usage table; for a disaggregated run, the hit rate by role and the transfers; and
    with a Mooncake *store*, its table and the P to D handoff's. Nothing without *stats* or *store*.
    *roles* maps a worker's ``host:port`` to its role, shown in its own column when the run is
    disaggregated; see :func:`worker_roles` for those it leaves out.
    """
    roles = worker_roles(stats, roles)
    worker = ["role", "worker"] if roles else ["worker"]
    if usage := kv_cache_usage_rows(stats, roles):
        reporter.table(
            [*worker, "mean %", "p90 %", "max %", "cached %", "transferred %", "computed %", "preemptions"],
            usage,
            title=USAGE_TITLE,
        )
        reporter.note(USAGE_CAPTION)
    if rates := hit_rate_rows(stats, roles or {w.endpoint: "server" for w in stats if store}, store is not None):
        reporter.table(
            ["role", "prompt tokens", "prefix cache %", "store hit rate %", "P to D handoff %", "computed %"],
            rates,
            title=HIT_RATE_TITLE,
        )
        reporter.note(HIT_RATE_CAPTION)
    if transfers := kv_transfer_rows(stats, roles):
        reporter.table(
            [*worker, "transfers", "GB moved", "summed transfer time (s)", "GB/s per transfer", "failed"],
            transfers,
            title=TRANSFER_TITLE,
        )
        reporter.note(TRANSFER_CAPTION)
    if store is None:
        return
    if handoff := handoff_rows(stats, roles):
        reporter.table(["measure", "value", "unit"], handoff, title=HANDOFF_TITLE, left={2})
        reporter.note(HANDOFF_CAPTION)
    reporter.table(["measure", "value", "unit"], mooncake_store_rows(store, stats), title=STORE_TITLE, left={2})
    reporter.note(STORE_CAPTION)

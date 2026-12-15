# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Each vLLM worker's KV cache usage, prefix cache hits, preemptions and NIXL KV cache transfers,
from the server metrics aiperf scraped during the profiling phase.
"""

import json
import logging
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_log = logging.getLogger(__name__)

__all__ = ["SERVER_METRICS_FILE", "WorkerKvStats", "worker_kv_stats"]

SERVER_METRICS_FILE = "server_metrics_export.json"

KV_CACHE_USAGE = "vllm:kv_cache_usage_perc"
NIXL_BYTES = "vllm:nixl_bytes_transferred"
NIXL_SECONDS = "vllm:nixl_xfer_time_seconds"
NIXL_FAILED = "vllm:nixl_num_failed_transfers"
PREFIX_HITS = "vllm:prefix_cache_hits"
PREFIX_QUERIES = "vllm:prefix_cache_queries"
EXTERNAL_HITS = "vllm:external_prefix_cache_hits"
EXTERNAL_QUERIES = "vllm:external_prefix_cache_queries"
PREEMPTIONS = "vllm:num_preemptions"


@dataclass(frozen=True)
class WorkerKvStats:
    """
    One worker, named by its metrics endpoint's ``host:port``: the % of its KV cache pool in use;
    the prompt tokens it looked up in its own prefix cache and found, and in the KV connector's
    (external); the requests it preempted for lack of KV cache; and the NIXL transfers it made,
    which vLLM counts on the side that pulls the KV cache (decode).
    """

    endpoint: str
    usage_avg_pct: float | None = None
    usage_p90_pct: float | None = None
    usage_max_pct: float | None = None
    transfers: int = 0
    bytes_transferred: float = 0.0
    transfer_seconds: float = 0.0
    failed_transfers: int = 0
    prefix_hits: float = 0.0
    prefix_queries: float = 0.0
    external_hits: float = 0.0
    external_queries: float = 0.0
    preemptions: int = 0

    @property
    def prefix_hit_pct(self) -> float | None:
        return 100 * self.prefix_hits / self.prefix_queries if self.prefix_queries > 0 else None

    @property
    def external_hit_pct(self) -> float | None:
        return 100 * self.external_hits / self.external_queries if self.external_queries > 0 else None

    @property
    def transfer_rate(self) -> float | None:
        """Bytes per second of transfer, over the summed time of transfers that may overlap; None without any."""
        return self.bytes_transferred / self.transfer_seconds if self.transfer_seconds > 0 else None


def _by_endpoint(metric: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        if endpoint:
            found.setdefault(endpoint, []).append(series.get("stats") or {})
    return found


def _pct(stats: list[dict[str, Any]], key: str, combine=statistics.mean) -> float | None:
    """*key* as a %, combined across the endpoint's engines."""
    values = [float(s[key]) for s in stats if s.get(key) is not None]
    return 100 * combine(values) if values else None


def _total(stats: list[dict[str, Any]], key: str) -> float:
    return sum(float(s.get(key) or 0) for s in stats)


def worker_kv_stats(artifact_dir: Path) -> list[WorkerKvStats]:
    """Each worker's KV cache figures from *artifact_dir*'s server metrics, by endpoint; [] without them."""
    path = Path(artifact_dir) / SERVER_METRICS_FILE
    try:
        metrics = json.loads(path.read_text()).get("metrics") or {}
    except FileNotFoundError:
        return []
    except (OSError, ValueError, AttributeError) as exc:
        _log.warning("Could not read %s: %s", path, exc)
        return []
    usage, sent, seconds, failed = (
        _by_endpoint(metrics.get(name)) for name in (KV_CACHE_USAGE, NIXL_BYTES, NIXL_SECONDS, NIXL_FAILED)
    )
    hits, queries, external_hits, external_queries, preemptions = (
        _by_endpoint(metrics.get(name))
        for name in (PREFIX_HITS, PREFIX_QUERIES, EXTERNAL_HITS, EXTERNAL_QUERIES, PREEMPTIONS)
    )
    return [
        WorkerKvStats(
            endpoint=endpoint,
            usage_avg_pct=_pct(usage.get(endpoint, []), "avg"),
            usage_p90_pct=_pct(usage.get(endpoint, []), "p90"),
            usage_max_pct=_pct(usage.get(endpoint, []), "max", max),
            transfers=int(_total(sent.get(endpoint, []), "count")),
            bytes_transferred=_total(sent.get(endpoint, []), "sum"),
            transfer_seconds=_total(seconds.get(endpoint, []), "sum"),
            failed_transfers=int(_total(failed.get(endpoint, []), "total")),
            prefix_hits=_total(hits.get(endpoint, []), "total"),
            prefix_queries=_total(queries.get(endpoint, []), "total"),
            external_hits=_total(external_hits.get(endpoint, []), "total"),
            external_queries=_total(external_queries.get(endpoint, []), "total"),
            preemptions=int(_total(preemptions.get(endpoint, []), "total")),
        )
        for endpoint in sorted(usage.keys() | sent.keys())
    ]

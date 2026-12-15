# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Each vLLM worker's KV cache usage, where its prompt tokens came from, its preemptions and its NIXL
KV cache transfers, from the server metrics aiperf scraped during the profiling phase.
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
PROMPT_TOKENS_BY_SOURCE = "vllm:prompt_tokens_by_source"
PREEMPTIONS = "vllm:num_preemptions"
#: prompt_tokens_by_source's sources: found in the worker's prefix cache, pulled over its KV connector, or prefilled
CACHE_HIT, KV_TRANSFER, COMPUTED = "local_cache_hit", "external_kv_transfer", "local_compute"


@dataclass(frozen=True)
class WorkerKvStats:
    """
    One worker, named by its metrics endpoint's ``host:port``: the % of its KV cache pool in use;
    its prompt tokens by where their KV cache came from; the requests it preempted for lack of KV
    cache; and the NIXL transfers it made, which vLLM counts on the side that pulls the KV cache
    (decode).
    """

    endpoint: str
    usage_avg_pct: float | None = None
    usage_p90_pct: float | None = None
    usage_max_pct: float | None = None
    transfers: int = 0
    bytes_transferred: float = 0.0
    transfer_seconds: float = 0.0
    failed_transfers: int = 0
    cached_tokens: float = 0.0
    transferred_tokens: float = 0.0
    computed_tokens: float = 0.0
    preemptions: int = 0

    def _share(self, tokens: float) -> float | None:
        total = self.cached_tokens + self.transferred_tokens + self.computed_tokens
        return 100 * tokens / total if total > 0 else None

    @property
    def cached_pct(self) -> float | None:
        """% of its prompt tokens found in its prefix cache; None when it counted none."""
        return self._share(self.cached_tokens)

    @property
    def transferred_pct(self) -> float | None:
        return self._share(self.transferred_tokens)

    @property
    def computed_pct(self) -> float | None:
        return self._share(self.computed_tokens)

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


def _by_source(metric: dict[str, Any] | None) -> dict[tuple[str, str], float]:
    """Each endpoint's total per ``source`` label, summed across its engines."""
    found: dict[tuple[str, str], float] = {}
    for series in (metric or {}).get("series") or []:
        endpoint = urlsplit(series.get("endpoint_url") or "").netloc
        source = (series.get("labels") or {}).get("source")
        if endpoint and source:
            found[endpoint, source] = found.get((endpoint, source), 0.0) + float(
                (series.get("stats") or {}).get("total") or 0
            )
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
    sources = _by_source(metrics.get(PROMPT_TOKENS_BY_SOURCE))
    preemptions = _by_endpoint(metrics.get(PREEMPTIONS))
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
            cached_tokens=sources.get((endpoint, CACHE_HIT), 0.0),
            transferred_tokens=sources.get((endpoint, KV_TRANSFER), 0.0),
            computed_tokens=sources.get((endpoint, COMPUTED), 0.0),
            preemptions=int(_total(preemptions.get(endpoint, []), "total")),
        )
        for endpoint in sorted(usage.keys() | sent.keys())
    ]

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
A vLLM worker's Prometheus ``/metrics`` read once: how full its KV cache pool is, and how many bytes
of KV cache it has pulled over NIXL since it started.
"""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

__all__ = ["MetricsUnavailable", "WorkerReading", "metric_values", "worker_reading"]

KV_CACHE_USAGE = "vllm:kv_cache_usage_perc"
NIXL_BYTES_TOTAL = "vllm:nixl_bytes_transferred_sum"

_SAMPLE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{[^}]*\})?\s+(\S+)")


class MetricsUnavailable(RuntimeError):
    """A worker's metrics could not be read."""


@dataclass(frozen=True)
class WorkerReading:
    """
    One worker, named by its metrics endpoint's ``host:port``: the % of its KV cache pool in use, and
    the bytes it has pulled over NIXL so far; None where it reports none.
    """

    endpoint: str
    kv_cache_usage_pct: float | None = None
    kv_bytes_transferred: float | None = None


def metric_values(text: str) -> dict[str, list[float]]:
    """Every sample in Prometheus text *text*, by metric name, one value per label set."""
    found: dict[str, list[float]] = {}
    for line in text.splitlines():
        if (match := _SAMPLE.match(line)) is None:
            continue
        try:
            found.setdefault(match.group(1), []).append(float(match.group(2)))
        except ValueError:
            continue
    return found


def worker_reading(url: str, timeout: float = 3.0) -> WorkerReading:
    """The worker serving metrics at *url*, read once; usage is averaged across its engines."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise MetricsUnavailable(f"{url}: {exc}") from exc
    values = metric_values(response.text)
    usage = values.get(KV_CACHE_USAGE)
    moved = values.get(NIXL_BYTES_TOTAL)
    return WorkerReading(
        endpoint=urlsplit(url).netloc or url,
        kv_cache_usage_pct=100 * sum(usage) / len(usage) if usage else None,
        kv_bytes_transferred=sum(moved) if moved else None,
    )

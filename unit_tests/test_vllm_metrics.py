# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for reading vLLM workers' KV cache metrics and charting them over a run."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.agentx.power import GpuSample, PowerSampler, PowerSummary
from production_test_framework.reporting.power import (
    TRANSFER_RATE_CAPTION,
    _transfer_rate_lines,
    _usage_lines,
    kv_cache_figure,
    report_power,
)
from production_test_framework.vllm.metrics import MetricsUnavailable, WorkerReading, metric_values, worker_reading

METRICS = """# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="Qwen/Qwen3-8B"} 0.75
vllm:nixl_bytes_transferred_count{engine="0",model_name="Qwen/Qwen3-8B"} 40.0
vllm:nixl_bytes_transferred_sum{engine="0",model_name="Qwen/Qwen3-8B"} 3.4903425024e+010
vllm:nixl_bytes_transferred_bucket{engine="0",le="+Inf",model_name="Qwen/Qwen3-8B"} 40.0
"""


def _response(text: str = METRICS, status: int = 200) -> MagicMock:
    response = MagicMock(text=text, status_code=status)
    response.raise_for_status.side_effect = None if status == 200 else requests.HTTPError(f"{status}")
    return response


class TestWorkerReading:
    def test_metric_values_keeps_every_label_set(self):
        values = metric_values(METRICS)
        assert values["vllm:kv_cache_usage_perc"] == [0.25, 0.75]
        assert values["vllm:nixl_bytes_transferred_sum"] == [3.4903425024e10]

    def test_reads_usage_averaged_across_engines_and_bytes_moved(self):
        with patch("production_test_framework.vllm.metrics.requests.get", return_value=_response()) as get:
            reading = worker_reading("http://node:8200/metrics")
        assert get.call_args.args[0] == "http://node:8200/metrics"
        assert reading == WorkerReading("node:8200", 50.0, 3.4903425024e10)

    def test_a_worker_without_nixl_reports_no_bytes(self):
        text = 'vllm:kv_cache_usage_perc{engine="0"} 0.1\n'
        with patch("production_test_framework.vllm.metrics.requests.get", return_value=_response(text)):
            reading = worker_reading("http://node:8080/metrics")
        assert (reading.kv_cache_usage_pct, reading.kv_bytes_transferred) == (pytest.approx(10.0), None)

    @pytest.mark.parametrize(
        "outcome", [requests.ConnectionError("refused"), _response(status=503)], ids=["unreachable", "error status"]
    )
    def test_an_unreadable_worker_raises(self, outcome):
        get = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
        with patch("production_test_framework.vllm.metrics.requests.get", **get):
            with pytest.raises(MetricsUnavailable, match="node:8100"):
                worker_reading("http://node:8100/metrics")


class TestSamplerWorkers:
    def test_samples_the_workers_with_the_gpus(self):
        sampler = PowerSampler()
        with patch("production_test_framework.agentx.power.threading.Thread"):
            sampler.start(["http://node:8100/metrics", "http://node:8200/metrics"])
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[]),
            patch(
                "production_test_framework.agentx.power.worker_reading",
                side_effect=[WorkerReading("node:8100", 10.0), MetricsUnavailable("node:8200: refused")],
            ),
        ):
            sampler._sample()
        summary = sampler.stop()
        assert [sample.workers for sample in summary.timeline] == [(WorkerReading("node:8100", 10.0),)]
        assert summary.errors == ["vLLM metrics: node:8200: refused"]

    def test_no_urls_reads_no_worker(self):
        sampler = PowerSampler()
        with (
            patch("production_test_framework.agentx.power.gpu_readings", return_value=[]),
            patch("production_test_framework.agentx.power.worker_reading") as read,
        ):
            sampler._sample()
        read.assert_not_called()
        assert sampler.stop().timeline == []


def _timeline(*samples: tuple[float, list[WorkerReading]]) -> PowerSummary:
    return PowerSummary(timeline=[GpuSample(seconds, (), tuple(workers)) for seconds, workers in samples])


DISAGG = _timeline(
    (0.0, [WorkerReading("node:8100", 20.0, 0.0), WorkerReading("node:8200", 40.0, 0.0)]),
    (5.0, [WorkerReading("node:8100", 30.0, 0.0), WorkerReading("node:8200", 60.0, 1.0e10)]),
    (10.0, [WorkerReading("node:8100", 40.0, 0.0), WorkerReading("node:8200", 80.0, 3.0e10)]),
)


class TestKvCacheFigure:
    def test_charts_usage_and_transfer_rate_under_a_worker_legend(self):
        figure = kv_cache_figure(DISAGG)
        assert "KV cache usage" in figure and "KV transfer rate" in figure
        assert "each vLLM worker" in figure and "mean of the workers" in figure

    def test_usage_has_every_worker_then_their_mean(self):
        assert _usage_lines(DISAGG.timeline) == [
            ("node:8100", [(0.0, 20.0), (5.0, 30.0), (10.0, 40.0)]),
            ("node:8200", [(0.0, 40.0), (5.0, 60.0), (10.0, 80.0)]),
            ("mean of the workers", [(0.0, 30.0), (5.0, 45.0), (10.0, 60.0)]),
        ]

    def test_transfer_rate_is_gigabytes_a_second_between_samples_for_workers_that_moved(self):
        assert _transfer_rate_lines(DISAGG.timeline) == [
            ("node:8200", [(5.0, 2.0), (10.0, 4.0)]),
            ("mean of the workers", [(5.0, 2.0), (10.0, 4.0)]),
        ]

    def test_an_aggregated_run_has_no_transfer_panel(self):
        workers = [(s, [WorkerReading("node:8080", 10.0 * s, 0.0)]) for s in (0.0, 5.0, 10.0)]
        summary = _timeline(*workers)
        assert _transfer_rate_lines(summary.timeline) == []
        figure = kv_cache_figure(summary)
        assert "KV cache usage" in figure and "KV transfer rate" not in figure

    def test_a_restarted_worker_does_not_chart_a_negative_rate(self):
        summary = _timeline(
            (0.0, [WorkerReading("node:8200", 1.0, 5.0e9)]),
            (5.0, [WorkerReading("node:8200", 1.0, 1.0e9)]),
            (10.0, [WorkerReading("node:8200", 1.0, 2.0e9)]),
            (15.0, [WorkerReading("node:8200", 1.0, 3.0e9)]),
        )
        assert _transfer_rate_lines(summary.timeline)[0] == ("node:8200", [(10.0, 0.2), (15.0, 0.2)])

    def test_no_worker_samples_draw_nothing(self):
        assert kv_cache_figure(PowerSummary()) == ""

    def test_report_power_adds_the_figure_and_the_transfer_caption(self):
        reporter = MagicMock()
        report_power(reporter, DISAGG)
        assert "vLLM KV cache" in [call.kwargs["title"] for call in reporter.figure.call_args_list]
        assert TRANSFER_RATE_CAPTION in [call.args[0] for call in reporter.note.call_args_list]

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the Mooncake FAST'25 traces: their download and the windows replayed from them."""

import hashlib
import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.workload import mooncake_workload, session_trace

REQUESTS = [
    {"timestamp": 0, "input_length": 6000, "output_length": 10, "hash_ids": [0]},
    {"timestamp": 1000, "input_length": 9000, "output_length": 10, "hash_ids": [0, 1]},
    {"timestamp": 2000, "input_length": 100, "output_length": 10, "hash_ids": [2]},
    {"timestamp": 3000, "input_length": 100, "output_length": 10, "hash_ids": [3]},
]
DATA = "".join(json.dumps(request) + "\n" for request in REQUESTS).encode()


def _trace(tmp_path, monkeypatch, data=DATA):
    monkeypatch.setitem(mooncake_workload.MOONCAKE_TRACES, "conversation", hashlib.sha256(data).hexdigest())
    return mooncake_workload.MooncakeTrace(root=tmp_path / "home")


def _source(tmp_path, data=DATA):
    source = tmp_path / "conversation_trace.jsonl"
    source.write_bytes(data)
    return source


class TestMooncakeTrace:
    def test_rejects_a_trace_mooncake_lacks(self):
        with pytest.raises(ValueError, match="conversation, toolagent, synthetic"):
            mooncake_workload.MooncakeTrace(name="arxiv")

    def test_copies_a_local_trace_once_and_records_it(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        assert trace.install(_source(tmp_path)) is True
        assert trace.path.read_bytes() == DATA
        assert json.loads(trace.marker.read_text())["commit"] == mooncake_workload.MOONCAKE_COMMIT
        assert trace.install(_source(tmp_path)) is False
        assert sorted(path.name for path in trace.path.parent.iterdir()) == [
            "conversation_trace.jsonl",
            "installed.json",
        ]

    def test_downloads_the_trace_at_the_pinned_commit(self, tmp_path, monkeypatch):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [DATA[:10], DATA[10:]]
        trace = _trace(tmp_path, monkeypatch)
        with patch.object(session_trace.requests, "get", return_value=response) as get:
            assert trace.install() is True
        assert get.call_args.args[0] == (
            "https://raw.githubusercontent.com/kvcache-ai/Mooncake/7472d4eafd1d9d10fd0c73d67c1530576a4b3892"
            "/FAST25-release/traces/conversation_trace.jsonl"
        )
        assert trace.is_installed()

    def test_rejects_a_checksum_mismatch(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        with pytest.raises(mooncake_workload.MooncakeInstallError, match="not the published"):
            trace.install(_source(tmp_path, DATA + b"\n"))
        assert not trace.is_installed()
        assert list(trace.path.parent.iterdir()) == []

    def test_reports_a_failed_download(self, tmp_path, monkeypatch):
        trace = _trace(tmp_path, monkeypatch)
        with patch.object(session_trace.requests, "get", side_effect=requests.ConnectionError("down")):
            with pytest.raises(mooncake_workload.MooncakeInstallError, match="could not fetch the Mooncake"):
                trace.install()


class TestTraceWindow:
    def test_counts_the_whole_trace(self, tmp_path):
        window = mooncake_workload.trace_window(_source(tmp_path))
        assert (window.requests, window.replayed, window.span_s) == (4, 4, 3.0)

    def test_offsets_are_inclusive_and_max_isl_leaves_out_longer_inputs(self, tmp_path):
        window = mooncake_workload.trace_window(_source(tmp_path), start_ms=1000, end_ms=2000, max_isl=8000)
        assert (window.requests, window.replayed, window.span_s) == (2, 1, 3.0)

    def test_counts_the_leading_blocks_an_earlier_replayed_request_sent(self, tmp_path):
        requests = [
            {"timestamp": 0, "input_length": 1000, "hash_ids": [0, 1]},
            {"timestamp": 1, "input_length": 9000, "hash_ids": [7]},
            {"timestamp": 2, "input_length": 1500, "hash_ids": [0, 1, 2]},
            {"timestamp": 3, "input_length": 1500, "hash_ids": [7, 0, 1]},
        ]
        source = _source(tmp_path, "".join(json.dumps(request) + "\n" for request in requests).encode())
        window = mooncake_workload.trace_window(source, max_isl=8000)
        assert (window.hit_blocks, window.total_blocks, window.prefix_hit_rate) == (2, 8, 0.25)

    def test_no_blocks_have_no_hit_rate(self):
        assert mooncake_workload.TraceWindow().prefix_hit_rate is None


def test_the_workload_reports_no_sessions():
    assert mooncake_workload.MooncakeWorkload.workload_name == "Mooncake"
    assert not mooncake_workload.MooncakeWorkload.has_sessions

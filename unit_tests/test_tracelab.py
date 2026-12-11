# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the TraceLab trace download and the sessions written for replay."""

import gzip
import hashlib
import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from production_test_framework.workload import tracelab


def _row(session, index, tokens_in=100, tokens_out=10):
    return {"session_id": session, "round_index": index, "input_tokens_total": tokens_in, "output_tokens": tokens_out}


def _write_trace(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return path


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def _trace(tmp_path, data=b"trace"):
    return tracelab.TraceLabTrace(root=tmp_path / "home", sha256=hashlib.sha256(data).hexdigest())


class TestTraceLabTrace:
    def test_copies_a_local_file_and_records_it(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"trace")
        trace = _trace(tmp_path)
        assert trace.install(source) is True
        assert trace.path.read_bytes() == b"trace"
        assert trace.is_installed()
        assert trace.install(source) is False

    def test_downloads_the_release(self, tmp_path):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"tr", b"ace"]
        trace = _trace(tmp_path)
        with patch.object(tracelab.requests, "get", return_value=response) as get:
            assert trace.install() is True
        assert get.call_args.args[0] == trace.url
        assert trace.path.read_bytes() == b"trace"

    def test_rejects_a_checksum_mismatch(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"other")
        trace = _trace(tmp_path)
        with pytest.raises(tracelab.TraceLabInstallError, match="SHA-256"):
            trace.install(source)
        assert not trace.path.exists()
        assert not trace.is_installed()

    def test_reports_a_failed_download(self, tmp_path):
        trace = _trace(tmp_path)
        with (
            patch.object(tracelab.requests, "get", side_effect=requests.ConnectionError("down")),
            pytest.raises(tracelab.TraceLabInstallError, match="down"),
        ):
            trace.install()
        assert not list(trace.path.parent.iterdir())

    def test_a_changed_checksum_reinstalls(self, tmp_path):
        source = tmp_path / "local.jsonl.gz"
        source.write_bytes(b"trace")
        _trace(tmp_path).install(source)
        assert not _trace(tmp_path, b"newer").is_installed()


class TestWriteSessions:
    def test_groups_each_session_in_round_order(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 1), _row("b", 0), _row("a", 0), _row("b", 1), _row("a", 2)],
        )
        summary = tracelab.write_sessions(trace, tmp_path / "out" / "s.jsonl.gz", max_context=1000)
        rows = _read(summary.path)
        assert [(row["session_id"], row["round_index"]) for row in rows] == [
            ("a", 0),
            ("a", 1),
            ("a", 2),
            ("b", 0),
            ("b", 1),
        ]
        assert (summary.sessions, summary.rounds, summary.trace_sessions, summary.fitting_sessions) == (2, 5, 2, 2)

    def test_drops_sessions_with_a_call_over_the_context(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 0), _row("long", 0), _row("long", 1, tokens_in=995, tokens_out=10)],
        )
        summary = tracelab.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000)
        assert {row["session_id"] for row in _read(summary.path)} == {"a"}
        assert (summary.fitting_sessions, summary.longest_call) == (1, 110)

    def test_drops_sessions_that_record_no_tokens(self, tmp_path):
        trace = _write_trace(
            tmp_path / "t.jsonl.gz",
            [_row("a", 0), _row("empty", 0, tokens_in=0, tokens_out=0), _row("empty", 1, tokens_in=0, tokens_out=0)],
        )
        summary = tracelab.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000)
        assert {row["session_id"] for row in _read(summary.path)} == {"a"}
        assert (summary.trace_sessions, summary.fitting_sessions) == (2, 1)

    def test_spreads_a_session_limit_over_the_trace(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl.gz", [_row(str(n), 0) for n in range(10)])
        summary = tracelab.write_sessions(trace, tmp_path / "s.jsonl.gz", max_context=1000, sessions=3)
        assert [row["session_id"] for row in _read(summary.path)] == ["0", "3", "6"]
        assert summary.sessions == 3

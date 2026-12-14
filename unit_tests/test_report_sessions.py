# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the session latency of an agentic replay."""

import json

import pytest

from production_test_framework.reporting import sessions
from production_test_framework.reporting.charts import percentile_figure


def _call(session, conversation, start, end, phase="profiling", cancelled=False):
    return {
        "metadata": {
            "x_correlation_id": session,
            "conversation_id": conversation,
            "credit_issued_ns": int(start * 1e9),
            "request_end_ns": int(end * 1e9),
            "benchmark_phase": phase,
            "was_cancelled": cancelled,
        },
        "metrics": {},
    }


def _export(tmp_path, *calls):
    path = tmp_path / "profile_export.jsonl"
    path.write_text("".join(json.dumps(call) + "\n" for call in calls))
    return path


@pytest.mark.parametrize(
    ("values", "quantile", "expected"),
    [([], 0.5, None), ([4.0], 0.9, 4.0), ([1.0, 2.0, 3.0, 4.0], 0.5, 2.5), ([3.0, 1.0, 2.0], 1.0, 3.0)],
)
def test_percentile(values, quantile, expected):
    assert sessions.percentile(values, quantile) == expected


class TestAiperfSessionLatency:
    def test_a_session_runs_from_its_first_call_issued_to_its_last_answer(self, tmp_path):
        export = _export(tmp_path, _call("a", "c", 10, 12), _call("a", "c", 13, 20), _call("b", "c", 5, 9))
        export.write_text(export.read_text() + json.dumps(_call("b", "c", 9, 11)) + "\n")
        latency = sessions.aiperf_session_latency(export)
        assert sorted(latency.durations) == [6.0, 10.0]
        assert latency.calls == [2, 2]
        assert latency.unfinished == 0

    def test_leaves_out_warmup_calls(self, tmp_path):
        latency = sessions.aiperf_session_latency(
            _export(tmp_path, _call("w", "c", 0, 100, phase="warmup"), _call("a", "c", 10, 12))
        )
        assert (latency.durations, latency.calls) == ([2.0], [1])

    def test_counts_a_cut_off_or_cancelled_session_as_unfinished(self, tmp_path):
        latency = sessions.aiperf_session_latency(
            _export(
                tmp_path,
                _call("whole", "c", 0, 1),
                _call("whole", "c", 1, 2),
                _call("cut", "c", 5, 6),
                _call("cancelled", "d", 0, 1, cancelled=True),
            )
        )
        assert (latency.sessions, latency.unfinished) == (1, 2)

    def test_none_without_a_readable_export(self, tmp_path):
        assert sessions.aiperf_session_latency(tmp_path / "missing.jsonl") is None
        assert sessions.aiperf_session_latency(_export(tmp_path)) is None
        (tmp_path / "bad.jsonl").write_text("not json\n")
        assert sessions.aiperf_session_latency(tmp_path / "bad.jsonl") is None


def test_session_rows_and_figure():
    latency = sessions.SessionLatency(durations=[10.0, 20.0, 30.0], calls=[2, 4, 6], unfinished=1)
    rows = {row[0]: row[1] for row in sessions.session_rows(latency)}
    assert rows["sessions finished"] == "3"
    assert rows["sessions unfinished"] == "1"
    assert rows["session duration mean"] == "20.0"
    assert rows["session duration p90"] == "28.0"
    assert rows["calls per session max"] == "6.0"
    figure = sessions.session_figure(latency)
    assert "Session duration" in figure and "30 s" in figure
    assert "Calls per session" in figure


def test_session_figure_is_empty_without_sessions():
    assert sessions.session_figure(sessions.SessionLatency()) == ""


def test_percentile_figure_labels_each_panel_with_its_unit():
    svg = percentile_figure([("Session", "whole session", "s", [("mean", 2.0), ("p99", 4.0)])])
    assert "4 s" in svg and "(s)" in svg
    assert percentile_figure([("Session", "whole session", "s", [("mean", 2.0)])]) == ""

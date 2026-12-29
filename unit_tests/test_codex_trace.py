# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the Codex SWE-bench Pro traces: their download and conversion to aiperf's multi_turn format."""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.workload import codex_trace, session_trace
from production_test_framework.workload.agentx_workload import AgentxWorkload


def _record(*calls):
    return {
        "conversations": [
            message
            for prompt, answer in calls
            for message in ({"from": "human", "value": prompt}, {"from": "gpt", "value": answer})
        ]
    }


RECORDS = [_record(("a b", "x" * 40), ("c", "y" * 8)), _record(("d", "z"))]
DATA = json.dumps(RECORDS).encode()


def _trace(tmp_path, monkeypatch, data=DATA, published=None):
    monkeypatch.setattr(codex_trace, "CODEX_SHA256", hashlib.sha256(published or data).hexdigest())
    source = tmp_path / "source.json"
    source.write_bytes(data)
    return codex_trace.CodexTrace(root=tmp_path / "home"), source


def _words(texts):
    return [len(text.split()) for text in texts]


def _sessions(records=RECORDS):
    return [codex_trace.CodexSession.parse(f"s{index}", record) for index, record in enumerate(records)]


def test_installs_once_and_reads_every_session(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch)
    assert trace.install(source) is True
    assert trace.install(source) is False
    sessions = trace.sessions()
    assert [session.name for session in sessions] == ["codex-000", "codex-001"]
    assert sessions[0].calls == (codex_trace.CodexCall("a b", 10), codex_trace.CodexCall("c", 2))
    assert sessions[1].calls == (codex_trace.CodexCall("d", 1),)


def test_downloads_the_pinned_revision(tmp_path, monkeypatch):
    trace, _ = _trace(tmp_path, monkeypatch)
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [DATA]
    with patch.object(session_trace.requests, "get", return_value=response) as get:
        assert trace.install() is True
    assert get.call_args.args[0].endswith(f"/resolve/{codex_trace.CODEX_REVISION}/codex_swebenchpro.json")


def test_leaves_nothing_behind_when_the_checksum_differs(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch, published=b"other")
    with pytest.raises(codex_trace.CodexInstallError, match="not the published"):
        trace.install(source)
    assert not trace.is_installed()
    assert list(trace.path.parent.iterdir()) == []


@pytest.mark.parametrize(
    "record",
    [
        {"conversations": []},
        {"conversations": [{"from": "human", "value": "a"}]},
        {"conversations": [{"from": "gpt", "value": "a"}, {"from": "human", "value": "b"}]},
        {},
    ],
)
def test_rejects_a_session_that_does_not_alternate(tmp_path, monkeypatch, record):
    trace, source = _trace(tmp_path, monkeypatch, json.dumps([record]).encode())
    trace.install(source)
    with pytest.raises(codex_trace.CodexInstallError, match="could not read"):
        trace.sessions()


def test_selects_sessions_spread_over_the_trace():
    sessions = _sessions([_record((str(index), "x")) for index in range(10)])
    assert [session.name for session in codex_trace.select_sessions(sessions, 4)] == ["s0", "s2", "s5", "s7"]
    assert codex_trace.select_sessions(sessions) == sessions
    assert codex_trace.select_sessions(sessions, 10) == sessions
    for count in (0, 11):
        with pytest.raises(ValueError, match="between 1 and 10"):
            codex_trace.select_sessions(sessions, count)


def test_writes_each_session_as_one_multi_turn_line(tmp_path):
    replay = codex_trace.write_multi_turn(_sessions(), tmp_path / "run" / "sessions.jsonl", 1000, _words)
    first, second = map(json.loads, replay.path.read_text().splitlines())
    assert first == {
        "session_id": "s0",
        "turns": [
            {"role": "user", "text": "a b", "output_length": 10},
            {"role": "user", "text": "c", "output_length": 2},
        ],
    }
    assert second["session_id"] == "s1"
    first_input = 2 + codex_trace.TEMPLATE_TOKENS
    second_input = first_input + 10 + 1 + codex_trace.TEMPLATE_TOKENS_PER_CALL
    assert (replay.sessions, replay.calls, replay.recorded_calls, replay.truncated) == (2, 3, 3, 0)
    assert replay.input_tokens == first_input + second_input + 1 + codex_trace.TEMPLATE_TOKENS
    assert replay.repeated_tokens == first_input + 10
    assert replay.output_tokens == 13
    assert replay.longest_call == second_input + 2


def test_cuts_a_session_at_the_context_and_skips_one_with_no_call_that_fits(tmp_path):
    fits_first = 2 + codex_trace.TEMPLATE_TOKENS + 10
    records = [RECORDS[0], _record(("e " * 50, "x"))]
    replay = codex_trace.write_multi_turn(_sessions(records), tmp_path / "s.jsonl", fits_first, _words)
    (line,) = replay.path.read_text().splitlines()
    assert len(json.loads(line)["turns"]) == 1
    assert (replay.sessions, replay.calls, replay.recorded_calls) == (1, 1, 3)
    assert (replay.truncated, replay.skipped, replay.longest_call) == (1, 1, fits_first)


def test_no_ratios_for_an_empty_replay(tmp_path):
    replay = codex_trace.write_multi_turn([], tmp_path / "s.jsonl", 100, _words)
    assert (replay.kept_ratio, replay.repeated_ratio) == (None, None)


def test_counts_tokens_in_the_harness_venv(monkeypatch):
    harness = SimpleNamespace(python=sys.executable)
    script = (
        "import json, sys; r = json.load(sys.stdin); print('noise'); print(json.dumps([len(t) for t in r['texts']]))"
    )
    monkeypatch.setattr(codex_trace, "COUNT_COMMAND", script)
    assert codex_trace.harness_token_counter(harness, "model")(["ab", "c"]) == [2, 1]
    monkeypatch.setattr(codex_trace, "COUNT_COMMAND", "raise SystemExit('gated')")
    with pytest.raises(RuntimeError, match="model's tokenizer:\ngated"):
        codex_trace.harness_token_counter(harness, "model")(["ab"])


def test_the_workload_reports_sessions_as_agentx_does():
    assert issubclass(codex_trace.CodexWorkload, AgentxWorkload)
    assert (codex_trace.CodexWorkload.workload_name, codex_trace.CodexWorkload.has_sessions) == ("Codex", True)

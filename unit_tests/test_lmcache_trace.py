# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the LMCache agent traces: their download and conversion to aiperf's mooncake_trace format."""

import io
import json
import tarfile
from unittest.mock import MagicMock, patch

import pytest

from production_test_framework.workload import lmcache_trace, session_trace
from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.lmcache_trace import AgentCall, AgentSession


def _line(timestamp, prompt, answer="ok", session="s"):
    return json.dumps({"timestamp": timestamp, "input": prompt, "output": answer, "session_id": session})


FILES = {
    "miniswe/a.jsonl": "\n".join([_line(3, "a b c"), _line(1, "a"), _line(2, "a b"), _line(4, ""), _line(5, "a", "")]),
    "taubench/empty.jsonl": "",
    "RepoAgent/trace.jsonl": "\n".join([_line(1, "x"), _line(2, "y")]),
    "pyCodeAGI/trace.jsonl": "\n".join(
        [_line(1, "p", session="1"), _line(2, "q", session="2"), _line(3, "r", session="1")]
    ),
    "memgpt/memgpt1.jsonl": '{"timestamp": 7, "input": "{"a":"b"}", "output": "{"usage":{"output_tokens":56}}", '
    '"session_id": "s"}\n',
    "miniswe_result/a.jsonl": "not a trace",
    "README.md": "read me",
}


def _archive(tmp_path, files=FILES, name="source.tar.gz", mtime=0):
    path = tmp_path / name
    with tarfile.open(path, "w:gz") as tar:
        for file, text in files.items():
            info = tarfile.TarInfo(f"repo-commit/{file}")
            info.size, info.mtime = len(text.encode()), mtime
            tar.addfile(info, io.BytesIO(text.encode()))
    return path


def _trace(tmp_path, monkeypatch, files=FILES):
    source = _archive(tmp_path, files)
    digest = lmcache_trace._digest(lmcache_trace._trace_files(source))
    monkeypatch.setattr(lmcache_trace, "LMCACHE_TRACE_SHA256", digest)
    return lmcache_trace.LmcacheTrace(root=tmp_path / "home"), source


def _words(texts):
    return [len(text.split()) for text in texts]


def _session(agent, *prompts, name=None):
    return AgentSession(name or f"{agent}-000", agent, tuple(AgentCall(prompt, "one two") for prompt in prompts))


def test_reads_each_agents_sessions_in_recorded_order(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch)
    assert trace.install(source) is True
    assert trace.install(source) is False
    sessions = {session.name: [call.prompt for call in session.calls] for session in trace.sessions()}
    assert sessions == {
        "memgpt-000": ['{"a":"b"}'],
        "miniswe-000": ["a", "a b", "a b c"],
        "pyCodeAGI-000": ["p", "r"],
        "pyCodeAGI-001": ["q"],
        "RepoAgent-000": ["x"],
        "RepoAgent-001": ["y"],
    }
    assert {lmcache_trace.session_agent(name) for name in sessions} == {"memgpt", "miniswe", "pyCodeAGI", "RepoAgent"}


def test_a_line_with_unescaped_quotes_keeps_its_recorded_output_tokens(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch)
    trace.install(source)
    (call,) = next(session for session in trace.sessions() if session.agent == "memgpt").calls
    assert call == AgentCall('{"a":"b"}', '{"usage":{"output_tokens":56}}', 56)


def test_downloads_the_pinned_commit(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch)
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [source.read_bytes()]
    with patch.object(session_trace.requests, "get", return_value=response) as get:
        assert trace.install() is True
    assert get.call_args.args[0].endswith(f"/tar.gz/{lmcache_trace.LMCACHE_TRACE_COMMIT}")


def test_takes_an_archive_packed_differently_with_the_same_traces(tmp_path, monkeypatch):
    trace, source = _trace(tmp_path, monkeypatch)
    files = dict(reversed(FILES.items())) | {"README.md": "changed"}
    other = _archive(tmp_path, files, "other.tar.gz", mtime=9)
    assert other.read_bytes() != source.read_bytes()
    assert trace.install(other) is True


@pytest.mark.parametrize("broken", ["changed", "not an archive"])
def test_leaves_nothing_behind_when_the_archive_is_not_the_traces(tmp_path, monkeypatch, broken):
    trace, source = _trace(tmp_path, monkeypatch)
    if broken == "changed":
        source = _archive(tmp_path, FILES | {"miniswe/a.jsonl": _line(1, "b")}, "other.tar.gz")
    else:
        source.write_text("nothing")
    with pytest.raises(lmcache_trace.LmcacheTraceInstallError, match="have SHA-256|could not read"):
        trace.install(source)
    assert not trace.is_installed()
    assert list(trace.path.parent.iterdir()) == []


@pytest.mark.parametrize("line", ["nonsense", '{"timestamp": 1, "input": "a"}'])
def test_rejects_a_line_that_is_not_a_call(tmp_path, monkeypatch, line):
    trace, source = _trace(tmp_path, monkeypatch, {"aider/a.jsonl": line})
    trace.install(source)
    with pytest.raises(lmcache_trace.LmcacheTraceInstallError, match="could not read"):
        trace.sessions()


def test_mixes_the_agents_sessions_evenly():
    sessions = [_session("aider", "a")] + [_session("miniswe", "a", name=f"miniswe-{n:03d}") for n in range(4)]
    names = [session.name for session in lmcache_trace.select_agents(sessions)]
    assert names == ["miniswe-000", "miniswe-001", "aider-000", "miniswe-002", "miniswe-003"]
    assert [session.name for session in lmcache_trace.select_agents(sessions, ["aider", "aider"])] == ["aider-000"]


def test_starts_an_agents_longest_answers_first():
    long = AgentSession("miniswe-001", "miniswe", (AgentCall("a", "x"), AgentCall("a", "y" * 9)))
    sessions = [_session("miniswe", "a"), long]
    assert [session.name for session in lmcache_trace.select_agents(sessions)] == ["miniswe-001", "miniswe-000"]


@pytest.mark.parametrize(("agents", "named"), [([], "none"), (["aider", "devin"], "devin")])
def test_rejects_agents_the_traces_do_not_have(agents, named):
    with pytest.raises(ValueError, match=f"not {named}"):
        lmcache_trace.select_agents([], agents)


def test_writes_each_call_with_its_whole_prompt(tmp_path):
    calls = (AgentCall("a", "x y z"), AgentCall("a b", "x", 9))
    session = AgentSession("memgpt-000", "memgpt", calls)
    replay = lmcache_trace.write_messages([session], tmp_path / "run" / "calls.jsonl", 1000, _words)
    assert list(map(json.loads, replay.path.read_text().splitlines())) == [
        {"session_id": "memgpt-000", "messages": [{"role": "user", "content": "a"}], "output_length": 3},
        {"session_id": "memgpt-000", "messages": [{"role": "user", "content": "a b"}], "output_length": 9},
    ]
    total = replay.total
    assert (total.sessions, total.calls, total.recorded_calls) == (1, 2, 2)
    assert (total.input_tokens, total.output_tokens, total.longest_call) == (3, 12, 11)


def test_leaves_out_only_the_calls_over_the_context(tmp_path):
    limit = lmcache_trace.TEMPLATE_TOKENS + 5
    sessions = [_session("aider", "a", "a b c d", "a b c"), _session("miniswe", "a b c d")]
    replay = lmcache_trace.write_messages(sessions, tmp_path / "c.jsonl", limit, _words)
    assert [json.loads(line)["messages"][0]["content"] for line in replay.path.read_text().splitlines()] == [
        "a",
        "a b c",
    ]
    aider, miniswe = replay.agents["aider"], replay.agents["miniswe"]
    assert (aider.sessions, aider.calls, aider.recorded_calls) == (1, 2, 3)
    assert (miniswe.sessions, miniswe.calls, miniswe.recorded_calls, miniswe.reusable_ratio) == (0, 0, 1, None)


def test_the_reusable_share_is_the_prefix_an_earlier_call_sent(tmp_path):
    block = "x" * lmcache_trace.BLOCK_CHARS
    other = "y" * lmcache_trace.BLOCK_CHARS
    sessions = [_session("aider", block + other, block + block), _session("miniswe", other + block)]
    replay = lmcache_trace.write_messages(sessions, tmp_path / "c.jsonl", 1000, lambda texts: [100] * len(texts))
    assert replay.agents["aider"].reusable_ratio == pytest.approx(0.25)
    assert replay.agents["miniswe"].reusable_ratio == 0


def test_the_workload_reports_sessions_as_agentx_does():
    assert issubclass(lmcache_trace.LmcacheTraceWorkload, AgentxWorkload)
    assert lmcache_trace.LmcacheTraceWorkload.has_sessions is True

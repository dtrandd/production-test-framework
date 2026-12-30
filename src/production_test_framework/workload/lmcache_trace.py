# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The LMCache agent traces (LMCache/lmcache-agent-trace, Apache-2.0): the model calls of several
agents, each with its whole prompt and its answer as text, replayed session by session with
aiperf's ``mooncake_trace`` loader, whose ``messages`` are sent as they are.
"""

import hashlib
import json
import re
import tarfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.codex_trace import TEMPLATE_TOKENS, TokenCounter
from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "DEFAULT_LMCACHE_TRACE_HOME",
    "LMCACHE_AGENTS",
    "LMCACHE_TRACE_COMMIT",
    "LMCACHE_TRACE_REPO",
    "AgentCall",
    "AgentLoad",
    "AgentReplay",
    "AgentSession",
    "LmcacheTrace",
    "LmcacheTraceInstallError",
    "LmcacheTraceWorkload",
    "select_agents",
    "session_agent",
    "write_messages",
]

LMCACHE_TRACE_REPO = "LMCache/lmcache-agent-trace"
LMCACHE_TRACE_COMMIT = "780bcc2979715150d8b9fd4737e026e625444cc9"
#: The SHA-256 of the traces' names and contents, as :func:`_digest` takes it: GitHub may pack the archive differently
LMCACHE_TRACE_SHA256 = "47995e086d94d37a67cfed6e6f484c10a0d7b5ffab5fc1fbe2221fc34c0e78c7"
DEFAULT_LMCACHE_TRACE_HOME = Path("~/.cache/lmcache-trace").expanduser()

#: The agents, by their directory in the repo
LMCACHE_AGENTS = {
    "aider": "Aider",
    "magagent": "Magentic-One",
    "memgpt": "MemGPT (Letta)",
    "miniswe": "mini-swe-agent",
    "opencode": "OpenCode",
    "pyCodeAGI": "pyCodeAGI",
    "RepoAgent": "RepoAgent",
    "taubench": "tau-bench",
}
#: Agents whose file holds several sessions, told apart by the calls' session_id
SESSIONS_BY_ID = ("pyCodeAGI",)
#: Agents whose calls do not follow from each other
SINGLE_CALLS = ("RepoAgent",)

#: memgpt's lines hold JSON strings whose quotes are not escaped
UNESCAPED_LINE = re.compile(
    r'\{"timestamp": (?P<timestamp>\d+), "input": "(?P<input>.*)", "output": "(?P<output>.*)", '
    r'"session_id": "(?P<session_id>\w+)"\}'
)
OUTPUT_TOKENS = re.compile(r'"output_tokens":(\d+)')

#: The characters compared at a time to find the prompt text sent before: about a 16-token block
BLOCK_CHARS = 64


class LmcacheTraceInstallError(TraceInstallError):
    """The traces could not be fetched, did not match their checksum, or could not be read."""


@dataclass(frozen=True)
class AgentCall:
    """One model call: its whole prompt, and the answer's text, or its token count where recorded."""

    prompt: str
    answer: str
    output_tokens: int | None = None


@dataclass(frozen=True)
class AgentSession:
    """The model calls of one agent's task, in the order they were made."""

    name: str
    agent: str
    calls: tuple[AgentCall, ...]


def session_agent(name: str) -> str:
    """The agent of the session called *name*."""
    return name.rpartition("-")[0]


def _row(line: str) -> dict[str, Any]:
    try:
        return json.loads(line)
    except ValueError:
        if not (match := UNESCAPED_LINE.fullmatch(line)):
            raise
    row: dict[str, Any] = {**match.groupdict(), "timestamp": int(match["timestamp"])}
    if tokens := OUTPUT_TOKENS.findall(row["output"]):
        row["output_tokens"] = int(tokens[-1])
    return row


def _groups(agent: str, rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if agent in SINGLE_CALLS:
        return [[row] for row in rows]
    if agent not in SESSIONS_BY_ID:
        return [rows]
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_id[str(row["session_id"])].append(row)
    return list(by_id.values())


def _agent_sessions(agent: str, files: Iterable[str]) -> list[AgentSession]:
    """The sessions of *agent*'s *files*, without the calls that record no prompt or no answer."""
    sessions: list[AgentSession] = []
    for text in files:
        rows = [_row(line) for line in text.split("\n") if line.strip()]
        rows = sorted((row for row in rows if row["input"] and row["output"]), key=lambda row: row["timestamp"])
        for group in _groups(agent, rows):
            if group:
                calls = tuple(AgentCall(row["input"], row["output"], row.get("output_tokens")) for row in group)
                sessions.append(AgentSession(f"{agent}-{len(sessions):03d}", agent, calls))
    return sessions


def _trace_files(archive: Path) -> dict[str, bytes]:
    """The agents' trace files in *archive*, a tar.gz of the repo, by their path in it."""
    files = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            _, _, name = member.name.partition("/")
            if (
                name.partition("/")[0] in LMCACHE_AGENTS
                and name.endswith(".jsonl")
                and (data := tar.extractfile(member))
            ):
                files[name] = data.read()
    return dict(sorted(files.items()))


def _digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, data in files.items():
        digest.update(f"{name} {len(data)}\n".encode())
        digest.update(data)
    return digest.hexdigest()


@dataclass(frozen=True)
class LmcacheTrace:
    """The traces under *root*: the repo's archive, downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_LMCACHE_TRACE_HOME

    @property
    def url(self) -> str:
        return f"https://codeload.github.com/{LMCACHE_TRACE_REPO}/tar.gz/{LMCACHE_TRACE_COMMIT}"

    @property
    def path(self) -> Path:
        return self.root / LMCACHE_TRACE_COMMIT[:12] / "lmcache-agent-trace.tar.gz"

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, LMCACHE_TRACE_SHA256)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the archive, and check the SHA-256 of the traces in it.
        Returns False when already installed. Raises :class:`LmcacheTraceInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(self.path)
        try:
            fetch(partial, self.url, source, label="LMCache agent traces", error=LmcacheTraceInstallError)
            digest = _digest(self._read(partial))
            if digest != LMCACHE_TRACE_SHA256:
                raise LmcacheTraceInstallError(
                    f"the LMCache agent traces from {source or self.url} have SHA-256 {digest}, "
                    f"not {LMCACHE_TRACE_SHA256} as at commit {LMCACHE_TRACE_COMMIT[:12]}"
                )
            partial.replace(self.path)
        finally:
            partial.unlink(missing_ok=True)
        mark_installed(self.path, LMCACHE_TRACE_SHA256, repo=LMCACHE_TRACE_REPO, commit=LMCACHE_TRACE_COMMIT)
        return True

    @staticmethod
    def _read(archive: Path) -> dict[str, bytes]:
        try:
            return _trace_files(archive)
        except (OSError, EOFError, tarfile.TarError) as exc:
            raise LmcacheTraceInstallError(f"could not read the LMCache agent traces in {archive}: {exc}") from exc

    def sessions(self) -> list[AgentSession]:
        """Every agent's sessions, agent by agent. Raises :class:`LmcacheTraceInstallError`."""
        by_agent: dict[str, list[str]] = {agent: [] for agent in LMCACHE_AGENTS}
        try:
            for name, data in self._read(self.path).items():
                by_agent[name.partition("/")[0]].append(data.decode())
            return [session for agent, files in by_agent.items() for session in _agent_sessions(agent, files)]
        except (ValueError, KeyError, TypeError) as exc:
            raise LmcacheTraceInstallError(f"could not read the LMCache agent traces in {self.path}: {exc}") from exc


def select_agents(sessions: Sequence[AgentSession], agents: Sequence[str] | None = None) -> list[AgentSession]:
    """
    The sessions of *agents*, or of every agent when None, mixed so that each agent's are spread
    evenly over the replay, those with the longest answers first: a long one started last would end
    alone. Raises ValueError for no agent or an unknown one.
    """
    wanted = list(LMCACHE_AGENTS) if agents is None else list(agents)
    if not wanted or (unknown := [agent for agent in wanted if agent not in LMCACHE_AGENTS]):
        named = ", ".join(map(str, unknown)) if wanted else "none"
        raise ValueError(f"agents must be some of {', '.join(LMCACHE_AGENTS)}, not {named}")
    placed = []
    for agent in dict.fromkeys(wanted):
        own = [session for session in sessions if session.agent == agent]
        own.sort(key=lambda session: sum(len(call.answer) for call in session.calls), reverse=True)
        placed += [((index + 0.5) / len(own), session.name, session) for index, session in enumerate(own)]
    return [session for *_, session in sorted(placed, key=lambda place: place[:2])]


@dataclass
class AgentLoad:
    """What :func:`write_messages` wrote of one agent's calls, or of all of them."""

    sessions: int = 0
    calls: int = 0
    recorded_calls: int = 0
    input_tokens: int = 0
    reusable_tokens: float = 0
    output_tokens: int = 0
    longest_call: int = 0

    @property
    def reusable_ratio(self) -> float | None:
        """The share of the input that starts a prompt as an earlier one did: an unlimited prefix cache's hit rate."""
        return self.reusable_tokens / self.input_tokens if self.input_tokens else None


@dataclass
class AgentReplay:
    """The file :func:`write_messages` wrote, and its load by agent."""

    path: Path
    agents: dict[str, AgentLoad] = field(default_factory=dict)

    @property
    def total(self) -> AgentLoad:
        loads = self.agents.values()
        return AgentLoad(
            sessions=sum(load.sessions for load in loads),
            calls=sum(load.calls for load in loads),
            recorded_calls=sum(load.recorded_calls for load in loads),
            input_tokens=sum(load.input_tokens for load in loads),
            reusable_tokens=sum(load.reusable_tokens for load in loads),
            output_tokens=sum(load.output_tokens for load in loads),
            longest_call=max((load.longest_call for load in loads), default=0),
        )


def _reusable_share(prompt: str, sent: set[int]) -> float:
    """The share of *prompt* that starts an earlier one, whose blocks *sent* holds; adds its own blocks."""
    prefix = found = 0
    matching = True
    for start in range(0, len(prompt) - BLOCK_CHARS + 1, BLOCK_CHARS):
        prefix = hash((prefix, prompt[start : start + BLOCK_CHARS]))
        matching = matching and prefix in sent
        found += matching
        sent.add(prefix)
    return found * BLOCK_CHARS / len(prompt)


def write_messages(
    sessions: Iterable[AgentSession], destination: Path, max_context: int, count_tokens: TokenCounter
) -> AgentReplay:
    """
    Write *sessions* to *destination* for aiperf's ``mooncake_trace`` loader, one line per call with
    its prompt as a user message, without the calls whose input and output would not fit
    *max_context* tokens.
    """
    sessions = list(sessions)
    calls = [call for session in sessions for call in session.calls]
    counts = count_tokens([call.prompt for call in calls] + [call.answer for call in calls])
    lengths = iter(zip(counts[: len(calls)], counts[len(calls) :], strict=True))
    replay = AgentReplay(destination)
    sent: set[int] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as out:
        for session in sessions:
            load = replay.agents.setdefault(session.agent, AgentLoad())
            written = 0
            for call in session.calls:
                prompt, answer = next(lengths)
                output = max(1, call.output_tokens or answer)
                load.recorded_calls += 1
                if prompt + TEMPLATE_TOKENS + output > max_context:
                    continue
                written += 1
                load.input_tokens += prompt
                load.reusable_tokens += prompt * _reusable_share(call.prompt, sent)
                load.output_tokens += output
                load.longest_call = max(load.longest_call, prompt + output)
                row = {
                    "session_id": session.name,
                    "messages": [{"role": "user", "content": call.prompt}],
                    "output_length": output,
                }
                out.write(json.dumps(row) + "\n")
            load.calls += written
            load.sessions += written > 0
    return replay


class LmcacheTraceWorkload(AgentxWorkload):
    """
    The calls :func:`write_messages` wrote, replayed and scored as an AgentX run: *aiperf_options*
    name them as ``input_file`` with ``custom_dataset_type: mooncake_trace``.
    """

    workload_name = "LMCache traces"

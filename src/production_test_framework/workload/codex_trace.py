# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The Codex SWE-bench Pro traces (Inferact/codex_swebenchpro_traces, MIT), replayed as multi-turn
chats with aiperf's ``multi_turn`` loader.
"""

import json
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from production_test_framework.workload.agentx_workload import AgentxWorkload
from production_test_framework.workload.harness import VenvHarness, tail, venv_environ
from production_test_framework.workload.session_trace import (
    TraceInstallError,
    fetch_verified,
    installed_marker,
    is_installed,
    mark_installed,
    partial_path,
)

__all__ = [
    "CODEX_DATASET",
    "CODEX_REVISION",
    "CODEX_SESSIONS",
    "DEFAULT_CODEX_HOME",
    "CodexCall",
    "CodexInstallError",
    "CodexReplay",
    "CodexSession",
    "CodexTrace",
    "CodexWorkload",
    "harness_token_counter",
    "select_sessions",
    "write_multi_turn",
]

CODEX_DATASET = "Inferact/codex_swebenchpro_traces"
CODEX_REVISION = "0d52ae8c75738117be9e58c7071bd9a5b43ff78f"
CODEX_FILE = "codex_swebenchpro.json"
CODEX_SHA256 = "670f1ae8325fd70aac6ae6bdf4b03bbbd740d6ac8f2b49d8a02daaee3193fbc3"
CODEX_SESSIONS = 610
DEFAULT_CODEX_HOME = Path("~/.cache/codex-trace").expanduser()

CHARS_PER_OUTPUT_TOKEN = 4
TEMPLATE_TOKENS = 128
TEMPLATE_TOKENS_PER_CALL = 16

COUNT_TIMEOUT = 900.0
COUNT_COMMAND = """
import json
import sys
from transformers import AutoTokenizer
request = json.load(sys.stdin)
tokenizer = AutoTokenizer.from_pretrained(request["tokenizer"], trust_remote_code=request["trust_remote_code"])
counts = [len(tokenizer.encode(text, add_special_tokens=False)) for text in request["texts"]]
print(json.dumps(counts))
"""

TokenCounter = Callable[[Sequence[str]], list[int]]


class CodexInstallError(TraceInstallError):
    """The traces could not be fetched, did not match their checksum, or could not be read."""


@dataclass(frozen=True)
class CodexCall:
    """One model call: the text it adds to the session, and its answer's length."""

    prompt: str
    output_tokens: int


@dataclass(frozen=True)
class CodexSession:
    """One SWE-bench Pro task's model calls, in order."""

    name: str
    calls: tuple[CodexCall, ...]

    @classmethod
    def parse(cls, name: str, record: dict[str, Any]) -> CodexSession:
        """Raises ValueError, KeyError or TypeError when *record* does not alternate human and gpt messages."""
        messages = record["conversations"]
        prompts, answers = messages[::2], messages[1::2]
        if (
            not messages
            or len(prompts) != len(answers)
            or any(message["from"] != "human" for message in prompts)
            or any(message["from"] != "gpt" for message in answers)
        ):
            raise ValueError(f"{name} does not alternate human and gpt messages")
        return cls(
            name,
            tuple(
                CodexCall(prompt["value"], max(1, round(len(answer["value"]) / CHARS_PER_OUTPUT_TOKEN)))
                for prompt, answer in zip(prompts, answers, strict=True)
            ),
        )


@dataclass(frozen=True)
class CodexTrace:
    """The traces under *root*: downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_CODEX_HOME

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{CODEX_DATASET}/resolve/{CODEX_REVISION}/{CODEX_FILE}"

    @property
    def path(self) -> Path:
        return self.root / CODEX_REVISION[:12] / CODEX_FILE

    @property
    def marker(self) -> Path:
        return installed_marker(self.path)

    def is_installed(self) -> bool:
        return is_installed(self.path, CODEX_SHA256)

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the traces, and check their SHA-256. Returns False when
        already installed. Raises :class:`CodexInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(self.path)
        try:
            fetch_verified(partial, self.url, CODEX_SHA256, source, label="Codex traces", error=CodexInstallError)
            partial.replace(self.path)
        finally:
            partial.unlink(missing_ok=True)
        mark_installed(self.path, CODEX_SHA256, dataset=CODEX_DATASET, revision=CODEX_REVISION)
        return True

    def sessions(self) -> list[CodexSession]:
        """Every session, named by its place in the dataset. Raises :class:`CodexInstallError`."""
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
            return [CodexSession.parse(f"codex-{index:03d}", record) for index, record in enumerate(records)]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CodexInstallError(f"could not read the Codex traces in {self.path}: {exc}") from exc


def select_sessions(sessions: Sequence[CodexSession], count: int | None = None) -> list[CodexSession]:
    """*count* sessions spread evenly over *sessions*, or all when None. Raises ValueError when there are too few."""
    if count is None:
        return list(sessions)
    if not 0 < count <= len(sessions):
        raise ValueError(f"sessions must be between 1 and {len(sessions)}, not {count}")
    return [sessions[index * len(sessions) // count] for index in range(count)]


def harness_token_counter(harness: VenvHarness, tokenizer: str, trust_remote_code: bool = True) -> TokenCounter:
    """Counts texts' tokens with *tokenizer* in *harness*' venv; RuntimeError when it cannot."""

    def count(texts: Sequence[str]) -> list[int]:
        request = json.dumps({"tokenizer": tokenizer, "trust_remote_code": trust_remote_code, "texts": list(texts)})
        try:
            done = subprocess.run(
                [str(harness.python), "-c", COUNT_COMMAND],
                input=request,
                capture_output=True,
                text=True,
                timeout=COUNT_TIMEOUT,
                env=venv_environ(PYTHONSAFEPATH="1"),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"could not count tokens with {tokenizer}'s tokenizer: {exc}") from exc
        if done.returncode != 0:
            raise RuntimeError(f"could not count tokens with {tokenizer}'s tokenizer:\n{tail(done.stderr)}")
        return json.loads(done.stdout.strip().splitlines()[-1])

    return count


@dataclass
class CodexReplay:
    """What :func:`write_multi_turn` wrote, and what did not fit."""

    path: Path
    sessions: int = 0
    calls: int = 0
    recorded_calls: int = 0
    truncated: int = 0
    skipped: int = 0
    input_tokens: int = 0
    repeated_tokens: int = 0
    output_tokens: int = 0
    longest_call: int = 0

    @property
    def kept_ratio(self) -> float | None:
        return self.calls / self.recorded_calls if self.recorded_calls else None

    @property
    def repeated_ratio(self) -> float | None:
        """The share of the input that the session's earlier calls already sent or generated."""
        return self.repeated_tokens / self.input_tokens if self.input_tokens else None


def write_multi_turn(
    sessions: Iterable[CodexSession], destination: Path, max_context: int, count_tokens: TokenCounter
) -> CodexReplay:
    """
    Write *sessions* to *destination* for aiperf's ``multi_turn`` loader, each cut before the
    first call whose input and output would not fit *max_context* tokens.
    """
    sessions = list(sessions)
    counts = iter(count_tokens([call.prompt for session in sessions for call in session.calls]))
    replay = CodexReplay(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as out:
        for session in sessions:
            lengths = [next(counts) for _ in session.calls]
            replay.recorded_calls += len(lengths)
            turns = []
            context = 0
            for call, length in zip(session.calls, lengths, strict=True):
                prompt = context + length + (TEMPLATE_TOKENS_PER_CALL if turns else TEMPLATE_TOKENS)
                if prompt + call.output_tokens > max_context:
                    break
                turns.append({"role": "user", "text": call.prompt, "output_length": call.output_tokens})
                replay.input_tokens += prompt
                replay.repeated_tokens += context
                replay.output_tokens += call.output_tokens
                context = prompt + call.output_tokens
                replay.longest_call = max(replay.longest_call, context)
            if not turns:
                replay.skipped += 1
                continue
            replay.sessions += 1
            replay.calls += len(turns)
            replay.truncated += len(turns) < len(lengths)
            out.write(json.dumps({"session_id": session.name, "turns": turns}) + "\n")
    return replay


class CodexWorkload(AgentxWorkload):
    """
    The sessions :func:`write_multi_turn` wrote, replayed and scored as an AgentX run:
    *aiperf_options* name them as ``input_file`` with ``custom_dataset_type: multi_turn``.
    """

    workload_name = "Codex"

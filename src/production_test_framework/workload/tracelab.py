# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
The TraceLab coding-agent trace (https://github.com/uw-syfi/TraceLab, CC BY 4.0): real Claude
Code and Codex sessions, one JSONL row per model call, with token counts and timing but no text.

:class:`TraceLabTrace` downloads a pinned release of it once. :func:`write_sessions` writes the
sessions whose every call fits a server's context, each session's rows together and in order, as
replay tools such as inference-perf's ``tracelab_trace_replay`` read them.
"""

import gzip
import hashlib
import json
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from production_test_framework.workload.harness import HarnessInstallError

__all__ = [
    "DEFAULT_TRACELAB_HOME",
    "TRACELAB_RELEASE",
    "SessionSummary",
    "TraceLabInstallError",
    "TraceLabTrace",
    "write_sessions",
]

TRACELAB_RELEASE = "v0.0.2"
TRACE_FILE = "syfi_coding_trace.jsonl.gz"
TRACE_URL = f"https://github.com/uw-syfi/TraceLab/releases/download/{TRACELAB_RELEASE}/{TRACE_FILE}"
TRACE_SHA256 = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"
DEFAULT_TRACELAB_HOME = Path("~/.cache/tracelab").expanduser()

DOWNLOAD_TIMEOUT = 120.0
CHUNK = 1 << 20


class TraceLabInstallError(HarnessInstallError):
    """The trace could not be fetched or did not match its checksum; the message says which."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        while chunk := data.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TraceLabTrace:
    """The release's trace under *root*: downloaded, or copied from a local file, once."""

    root: Path = DEFAULT_TRACELAB_HOME
    release: str = TRACELAB_RELEASE
    url: str = TRACE_URL
    sha256: str = TRACE_SHA256

    @property
    def path(self) -> Path:
        return self.root / self.release / TRACE_FILE

    @property
    def marker(self) -> Path:
        return self.path.with_name("installed.json")

    def is_installed(self) -> bool:
        try:
            installed = json.loads(self.marker.read_text(encoding="utf-8"))
        except OSError, ValueError:
            return False
        return installed.get("sha256") == self.sha256 and self.path.is_file()

    def install(self, source: Path | None = None) -> bool:
        """
        Copy *source*, or else download the release's trace, and check its SHA-256; returns False
        when already installed. Raises :class:`TraceLabInstallError`.
        """
        if self.is_installed():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".partial")
        try:
            if source:
                shutil.copyfile(source, partial)
            else:
                with requests.get(self.url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
                    response.raise_for_status()
                    with partial.open("wb") as sink:
                        for chunk in response.iter_content(CHUNK):
                            sink.write(chunk)
        except (OSError, requests.RequestException) as exc:
            partial.unlink(missing_ok=True)
            raise TraceLabInstallError(f"could not fetch the TraceLab trace from {source or self.url}: {exc}") from exc
        if (digest := _sha256(partial)) != self.sha256:
            partial.unlink()
            raise TraceLabInstallError(
                f"TraceLab trace from {source or self.url} has SHA-256 {digest}, not the {self.release} "
                f"release's {self.sha256}"
            )
        partial.replace(self.path)
        self.marker.write_text(json.dumps({"release": self.release, "sha256": self.sha256}) + "\n", encoding="utf-8")
        return True


@dataclass
class SessionSummary:
    """What :func:`write_sessions` wrote, and how many sessions the trace has and fit."""

    path: Path
    sessions: int = 0
    rounds: int = 0
    trace_sessions: int = 0
    fitting_sessions: int = 0
    longest_call: int = 0


def _rows(trace: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with gzip.open(trace, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                row = json.loads(line)
                yield str(row.get("session_id")), row


def _call_tokens(row: dict[str, Any]) -> int:
    return int(row.get("input_tokens_total") or 0) + int(row.get("output_tokens") or 0)


def write_sessions(trace: Path, destination: Path, max_context: int, sessions: int | None = None) -> SessionSummary:
    """
    Write to *destination* (gzipped JSONL) the sessions of *trace* whose every call's input and
    output fit *max_context* tokens: *sessions* of them spread evenly over the trace, or all.
    Sessions whose calls record no tokens are left out: there is nothing in them to replay.
    Each session's rows are written together, ordered by ``round_index``.
    """
    longest: dict[str, int] = {}
    for session, row in _rows(trace):
        longest[session] = max(longest.get(session, 0), _call_tokens(row))
    fitting = [session for session, tokens in longest.items() if 0 < tokens <= max_context]
    step = max(1, len(fitting) // sessions) if sessions else 1
    chosen = fitting[::step][:sessions] if sessions else fitting
    wanted = set(chosen)
    rows: dict[str, list[dict[str, Any]]] = {session: [] for session in chosen}
    for session, row in _rows(trace):
        if session in wanted:
            rows[session].append(row)
    summary = SessionSummary(destination, trace_sessions=len(longest), fitting_sessions=len(fitting))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "wt", encoding="utf-8") as out:
        for session in chosen:
            ordered = sorted(rows[session], key=lambda row: int(row.get("round_index") or 0))
            for row in ordered:
                out.write(json.dumps(row) + "\n")
            summary.sessions += 1
            summary.rounds += len(ordered)
            summary.longest_call = max(summary.longest_call, longest[session])
    return summary

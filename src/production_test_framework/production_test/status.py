# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""A run's live status: a table redrawn in place on a terminal, else one log line per change."""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

from .log import FILE_ONLY
from .runner import EventSink, State, StatusEvent

__all__ = ["StatusBoard", "status_display"]

_log = logging.getLogger(__name__)

_STYLES = {
    State.PENDING: "dim",
    State.RUNNING: "cyan",
    State.DONE: "green",
    State.WARN: "yellow",
    State.FAIL: "bold red",
    State.SKIPPED: "dim",
}


@dataclass
class _Row:
    stage: str
    target: str
    state: State = State.PENDING
    detail: str = ""
    started: float | None = None
    finished: float | None = None

    def elapsed(self, now: float) -> str:
        if self.started is None:
            return ""
        return f"{(self.finished or now) - self.started:.1f}s"


class StatusBoard:
    """The latest state of every step seen so far; safe to update from several threads."""

    def __init__(self, clock=time.monotonic):
        self._rows: dict[tuple[str, str], _Row] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def update(self, event: StatusEvent) -> None:
        with self._lock:
            row = self._rows.setdefault((event.stage, event.target), _Row(event.stage, event.target))
            now = self._clock()
            if event.state is State.RUNNING and (row.started is None or row.finished is not None):
                row.started, row.finished = now, None
            if event.state.finished:
                row.finished = now
            row.state = event.state
            if event.detail or event.state.finished:
                row.detail = event.detail

    def rows(self) -> list[_Row]:
        with self._lock:
            return list(self._rows.values())

    def __rich__(self) -> Table:
        now = self._clock()
        table = Table(title="\nTest status", expand=False)
        for column in ("Stage", "Target", "State", "Elapsed", "Detail"):
            table.add_column(column, overflow="fold")
        for row in self.rows():
            table.add_row(
                Text(row.stage, style="bold" if not row.target else ""),
                row.target or "-",
                Text(row.state.value, style=_STYLES[row.state]),
                row.elapsed(now),
                row.detail,
            )
        return table


def _log_event(event: StatusEvent, console: bool = True) -> None:
    level = {State.WARN: logging.WARNING, State.FAIL: logging.ERROR}.get(event.state, logging.INFO)
    where = f"{event.stage}/{event.target}" if event.target else event.stage
    detail = f" ({event.detail})" if event.detail else ""
    _log.log(level, "%s: %s%s", where, event.state.value, detail, extra=None if console else FILE_ONLY)


Pause = Callable[[], AbstractContextManager[None]]


@contextmanager
def status_display(console: Console, live: bool) -> Iterator[tuple[EventSink, Pause]]:
    """An event sink, and a context manager that pauses the live table while prompting."""
    if not (live and console.is_terminal):
        yield _log_event, nullcontext
        return

    board = StatusBoard()

    with Live(board, console=console, refresh_per_second=4, transient=False) as display:

        def redraw(event: StatusEvent) -> None:
            board.update(event)
            _log_event(event, console=False)

        @contextmanager
        def pause() -> Iterator[None]:
            # Clear the table while prompting, so it is not left behind as a stale copy.
            display.transient = True
            display.stop()
            try:
                yield
            finally:
                display.transient = False
                display.start()

        yield redraw, pause
        display.refresh()

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Run the production test's stages in order, reporting each step's state as it changes."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from rich.console import RenderableType

from .settings import RunSettings

__all__ = ["CredentialPrompt", "EventSink", "RunContext", "Runner", "Stage", "State", "StatusEvent"]

_log = logging.getLogger(__name__)


class State(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    WARN = "warn"
    FAIL = "fail"
    SKIPPED = "skipped"

    @property
    def finished(self) -> bool:
        return self not in (State.PENDING, State.RUNNING)


@dataclass(frozen=True)
class StatusEvent:
    """A step of *stage* changed state. An empty *target* is the stage as a whole."""

    stage: str
    target: str
    state: State
    detail: str = ""


EventSink = Callable[[StatusEvent], None]

#: Asked for a username and password to retry *hosts* with; None (or an empty username) skips them.
CredentialPrompt = Callable[[list[str], str | None], tuple[str, str] | None]


@dataclass
class RunContext:
    """What every stage of a run can read, and where stages leave results for later ones."""

    settings: RunSettings
    results: dict[str, Any] = field(default_factory=dict)
    ask_credentials: CredentialPrompt | None = None

    @property
    def output_dir(self) -> Path:
        return self.settings.output.dir


class Stage(Protocol):
    name: str

    def run(self, ctx: RunContext, emit: EventSink) -> State:
        """Do the stage's work, emitting events for its steps; the state is the stage's outcome."""
        ...

    def summary(self, ctx: RunContext) -> RenderableType | None:
        """What to print once the run is over, or None."""
        ...


class Runner:
    """Runs stages in order. A failed stage skips the ones after it, since they build on it."""

    def __init__(self, stages: Sequence[Stage], emit: EventSink):
        self.stages = list(stages)
        self.emit = emit

    def run(self, ctx: RunContext) -> dict[str, State]:
        outcomes: dict[str, State] = {}
        for stage in self.stages:
            self.emit(StatusEvent(stage.name, "", State.PENDING))
        for stage in self.stages:
            if any(state is State.FAIL for state in outcomes.values()):
                outcomes[stage.name] = State.SKIPPED
                self.emit(StatusEvent(stage.name, "", State.SKIPPED, "an earlier stage failed"))
                continue
            self.emit(StatusEvent(stage.name, "", State.RUNNING))
            try:
                state = stage.run(ctx, self.emit)
            except Exception as exc:
                _log.debug("stage %s failed", stage.name, exc_info=True)
                state = State.FAIL
                self.emit(StatusEvent(stage.name, "", state, f"{type(exc).__name__}: {exc}"))
            else:
                self.emit(StatusEvent(stage.name, "", state))
            outcomes[stage.name] = state
        return outcomes

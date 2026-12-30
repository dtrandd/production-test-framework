# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Token efficiency: what each correct answer cost in output tokens, time and energy.

A graded run's answers (each one's group, whether it was correct and the tokens generated for it)
are combined with the run's duration and the energy a power sampler measured. Answers are batched,
so a group's share of the run's time and energy is its share of the tokens generated. Where each
answer's own time is known, from its question being issued to its answer, a group also has the
median and 90th percentile of its correct answers' times.

Productivity per watt is the questions answered correctly per hour per watt, which is questions per
watt-hour, over all of the energy used. A question asked several times is answered correctly when any
of its repeats is. Asking for less than 100% correct lets wrong questions make up the rest of the
count. Correct answers' output tokens per second per watt are their tokens per joule.
"""

import json
import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .agentx.run_power import gpu_energy_joules

__all__ = [
    "ALL_GROUPS",
    "DEFAULT_MIN_CORRECT_PCT",
    "JOULES_PER_WH",
    "Answer",
    "TokenEfficiency",
    "check_min_correct_pct",
    "gpu_energy_joules",
    "read_graded_answers",
    "token_efficiency",
]

#: The group name of the row covering every answer.
ALL_GROUPS = "all"

JOULES_PER_WH = 3600.0

#: The percentage of the questions productivity counts that must be answered correctly.
DEFAULT_MIN_CORRECT_PCT = 100.0


@dataclass(frozen=True)
class Answer:
    """
    One graded answer: its sample, its group (e.g. the dataset), whether it was correct, its output
    tokens, the seconds from its question being issued to its answer, where known, and its question,
    which its repeats share; an answer without one is its question's only one.
    """

    sample: int
    group: str
    correct: bool
    tokens: int
    seconds: float | None = None
    question: int | None = None


@dataclass(frozen=True)
class TokenEfficiency:
    """
    One group's answers, with the time and energy apportioned to them; None where not measured.
    *questions* counts its distinct questions, and *correct_questions* those any repeat answered
    correctly; at least *min_correct_pct* of :attr:`counted_questions` are such.
    """

    group: str
    answers: int
    correct: int
    tokens: int
    correct_tokens: int
    seconds: float | None = None
    gpu_joules: float | None = None
    server_joules: float | None = None
    correct_answer_seconds: tuple[float, ...] = ()
    gpu_watts: float | None = None
    server_watts: float | None = None
    questions: int = 0
    correct_questions: int = 0
    min_correct_pct: float = DEFAULT_MIN_CORRECT_PCT

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.answers if self.answers else None

    @property
    def tokens_per_answer(self) -> float | None:
        return self.tokens / self.answers if self.answers else None

    @property
    def tokens_per_correct(self) -> float | None:
        """Every output token of the group, wrong answers' included, per correct answer."""
        return self.tokens / self.correct if self.correct else None

    @property
    def wrong(self) -> int:
        return self.answers - self.correct

    @property
    def wrong_tokens(self) -> int:
        return self.tokens - self.correct_tokens

    @property
    def mean_correct_answer_tokens(self) -> float | None:
        """The mean length of a correct answer, in output tokens."""
        return _per(self.correct_tokens, self.correct)

    @property
    def mean_wrong_answer_tokens(self) -> float | None:
        """The mean length of a wrong answer, in output tokens."""
        return _per(self.wrong_tokens, self.wrong)

    @property
    def wasted_token_share(self) -> float | None:
        """The share of the group's output tokens spent on wrong answers."""
        return self.wrong_tokens / self.tokens if self.tokens else None

    @property
    def seconds_per_correct(self) -> float | None:
        return self._per_correct(self.seconds)

    @property
    def gpu_wh_per_correct(self) -> float | None:
        return self._per_correct(self.gpu_joules, JOULES_PER_WH)

    @property
    def server_wh_per_correct(self) -> float | None:
        return self._per_correct(self.server_joules, JOULES_PER_WH)

    @property
    def median_seconds_to_correct(self) -> float | None:
        """The median time from a question being issued to a correct answer."""
        return statistics.median(self.correct_answer_seconds) if self.correct_answer_seconds else None

    @property
    def p90_seconds_to_correct(self) -> float | None:
        times = self.correct_answer_seconds
        if len(times) < 2:
            return times[0] if times else None
        return statistics.quantiles(times, n=10, method="inclusive")[-1]

    @property
    def counted_questions(self) -> int:
        """The most questions of which at least *min_correct_pct* are answered correctly."""
        return min(self.questions, math.floor(round(100 * self.correct_questions / self.min_correct_pct, 6)))

    @property
    def productive_per_gpu_wh(self) -> float | None:
        """Counted questions per watt-hour of GPU energy: questions an hour per watt."""
        return _per(self.counted_questions * JOULES_PER_WH, self.gpu_joules)

    @property
    def productive_per_server_wh(self) -> float | None:
        return _per(self.counted_questions * JOULES_PER_WH, self.server_joules)

    @property
    def correct_tokens_per_gpu_joule(self) -> float | None:
        """Correct answers' output tokens per joule of GPU energy: their tokens a second per watt."""
        return _per(self.correct_tokens, self.gpu_joules)

    @property
    def correct_tokens_per_server_joule(self) -> float | None:
        return _per(self.correct_tokens, self.server_joules)

    def _per_correct(self, total: float | None, scale: float = 1.0) -> float | None:
        return total / scale / self.correct if total is not None and self.correct else None


def _per(value: float | None, divisor: float | None) -> float | None:
    return value / divisor if value is not None and divisor else None


def check_min_correct_pct(value: float) -> float:
    """*value* when it is a percentage above 0 and up to 100; ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 100:
        raise ValueError(f"min_correct_pct must be a number above 0 and up to 100, not {value!r}")
    return float(value)


def _by_question(answers: Iterable[Answer]) -> list[list[Answer]]:
    """*answers* grouped into the repeats of each question."""
    questions: dict[tuple, list[Answer]] = {}
    for number, answer in enumerate(answers):
        key = (answer.group, "answer", number) if answer.question is None else (answer.group, answer.question)
        questions.setdefault(key, []).append(answer)
    return list(questions.values())


def token_efficiency(
    answers: Iterable[Answer],
    seconds: float | None = None,
    gpu_joules: float | None = None,
    server_joules: float | None = None,
    min_correct_pct: float = DEFAULT_MIN_CORRECT_PCT,
) -> list[TokenEfficiency]:
    """
    Each group's efficiency, by group name, then every answer's as :data:`ALL_GROUPS`; [] without
    answers. At least *min_correct_pct* of the questions productivity counts are answered
    correctly.
    """
    min_correct_pct = check_min_correct_pct(min_correct_pct)
    answers = list(answers)
    gpu_watts = _per(gpu_joules, seconds)
    server_watts = _per(server_joules, seconds)
    total_tokens = sum(answer.tokens for answer in answers)
    groups = sorted({answer.group for answer in answers})

    def share(value: float | None, tokens: int) -> float | None:
        return value * tokens / total_tokens if value is not None and total_tokens else None

    def summary(group: str, members: list[Answer]) -> TokenEfficiency:
        tokens = sum(answer.tokens for answer in members)
        questions = _by_question(members)
        return TokenEfficiency(
            group=group,
            answers=len(members),
            correct=sum(answer.correct for answer in members),
            tokens=tokens,
            correct_tokens=sum(answer.tokens for answer in members if answer.correct),
            seconds=share(seconds, tokens),
            gpu_joules=share(gpu_joules, tokens),
            server_joules=share(server_joules, tokens),
            correct_answer_seconds=tuple(a.seconds for a in members if a.correct and a.seconds is not None),
            gpu_watts=gpu_watts,
            server_watts=server_watts,
            questions=len(questions),
            correct_questions=sum(any(answer.correct for answer in question) for question in questions),
            min_correct_pct=min_correct_pct,
        )

    if not answers:
        return []
    rows = [summary(group, [a for a in answers if a.group == group]) for group in groups]
    return [*rows, summary(ALL_GROUPS, answers)] if len(rows) > 1 else [summary(ALL_GROUPS, answers)]


def read_graded_answers(path: Path) -> list[Answer]:
    """
    The answers in an evaluation's results file, whose ``detailed_results`` list each answer's
    ``qsl_idx``, ``dataset``, ``is_correct`` and ``token_count``; [] when it has none.
    """
    try:
        details = json.loads(path.read_text(encoding="utf-8")).get("detailed_results") or []
        return [
            Answer(int(item["qsl_idx"]), str(item["dataset"]), bool(item["is_correct"]), int(item["token_count"]))
            for item in details
        ]
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        return []

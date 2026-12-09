# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""Report what each correct answer of a graded run cost in output tokens, time and energy."""

from collections.abc import Sequence

from ..agentx.power import PowerSummary
from ..token_efficiency import Answer, TokenEfficiency, gpu_energy_joules, token_efficiency
from .formatting import format_number

__all__ = ["report_token_efficiency", "run_efficiency", "token_efficiency_rows"]

HEADERS = [
    "group",
    "answers",
    "correct",
    "accuracy %",
    "output tokens / answer",
    "output tokens / correct answer",
    "tokens on wrong answers %",
    "run time (s) / correct answer",
    "median time (s) to a correct answer",
    "p90 time (s) to a correct answer",
    "GPU Wh / correct answer",
    "server Wh / correct answer",
]

CAPTION = (
    "Per correct answer: every output token, second of the run and watt-hour the group used, wrong "
    "answers' included, divided by its correct answers. Answers are batched, so each group's share of "
    "the run's time and energy is its share of the output tokens; the run's time and energy cover the "
    "power sampling window, from the workload's start to the poll that saw it finish. Time to a correct "
    "answer is each correct answer's own, from LoadGen issuing its question to the answer, queueing "
    "behind other questions included."
)


def run_efficiency(answers: Sequence[Answer], power: PowerSummary | None) -> list[TokenEfficiency]:
    """*answers*' efficiency, with the time and energy *power* measured over its sampling window."""
    timeline = power.timeline if power else []
    seconds = timeline[-1].seconds - timeline[0].seconds if len(timeline) > 1 else None
    server = power.server_avg_w if power else None
    return token_efficiency(
        answers,
        seconds=seconds,
        gpu_joules=gpu_energy_joules(timeline),
        server_joules=server * seconds if server is not None and seconds is not None else None,
    )


def _percent(value: float | None) -> str:
    return format_number(value * 100 if value is not None else None, ".1f")


def token_efficiency_rows(rows: Sequence[TokenEfficiency]) -> list[list[str]]:
    return [
        [
            row.group,
            format_number(row.answers, "d"),
            format_number(row.correct, "d"),
            _percent(row.accuracy),
            format_number(row.tokens_per_answer, ".0f"),
            format_number(row.tokens_per_correct, ".0f"),
            _percent(row.wasted_token_share),
            format_number(row.seconds_per_correct, ".2f"),
            format_number(row.median_seconds_to_correct, ".1f"),
            format_number(row.p90_seconds_to_correct, ".1f"),
            format_number(row.gpu_wh_per_correct, ".3f"),
            format_number(row.server_wh_per_correct, ".3f"),
        ]
        for row in rows
    ]


def report_token_efficiency(reporter, answers: Sequence[Answer], power: PowerSummary | None) -> None:
    """A table of each group's token efficiency, and every answer's, when the run graded its answers."""
    rows = run_efficiency(answers, power)
    if not rows:
        return
    reporter.table(HEADERS, token_efficiency_rows(rows), title="Token efficiency", left={0})
    reporter.note(CAPTION)

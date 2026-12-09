# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
Report what each correct answer of a graded run cost in output tokens, time and energy, and its
intelligence per watt and per joule.
"""

from collections.abc import Callable, Sequence

from ..agentx.power import PowerSummary
from ..token_efficiency import Answer, TokenEfficiency, gpu_energy_joules, token_efficiency
from .formatting import format_number

__all__ = ["MEASURES", "report_token_efficiency", "run_efficiency", "token_efficiency_rows"]

#: (measure, unit, value of a group, scale shown, format); one table row each, a column per group.
Measure = tuple[str, str, Callable[[TokenEfficiency], float | None], float, str]

MEASURES: tuple[Measure, ...] = (
    ("answers", "", lambda row: row.answers, 1, "d"),
    ("correct answers", "", lambda row: row.correct, 1, "d"),
    ("accuracy", "%", lambda row: row.accuracy, 100, ".1f"),
    ("output tokens / answer", "tokens", lambda row: row.tokens_per_answer, 1, ".0f"),
    ("output tokens / correct answer", "tokens", lambda row: row.tokens_per_correct, 1, ".0f"),
    ("output tokens on wrong answers", "%", lambda row: row.wasted_token_share, 100, ".1f"),
    ("run time / correct answer", "s", lambda row: row.seconds_per_correct, 1, ".2f"),
    ("median time to a correct answer", "s", lambda row: row.median_seconds_to_correct, 1, ".1f"),
    ("p90 time to a correct answer", "s", lambda row: row.p90_seconds_to_correct, 1, ".1f"),
    ("GPU energy / correct answer", "Wh", lambda row: row.gpu_wh_per_correct, 1, ".3f"),
    ("server energy / correct answer", "Wh", lambda row: row.server_wh_per_correct, 1, ".3f"),
    ("GPU power, mean of the run", "W", lambda row: row.gpu_watts, 1, ".0f"),
    ("server power, mean of the run", "W", lambda row: row.server_watts, 1, ".0f"),
    ("intelligence per watt, GPU (IPW)", "accuracy/W ×10⁻³", lambda row: row.gpu_ipw, 1e3, ".2f"),
    ("intelligence per joule, GPU (IPJ)", "accuracy/J ×10⁻⁵", lambda row: row.gpu_ipj, 1e5, ".2f"),
    ("intelligence per watt, server", "accuracy/W ×10⁻³", lambda row: row.server_ipw, 1e3, ".2f"),
    ("intelligence per joule, server", "accuracy/J ×10⁻⁵", lambda row: row.server_ipj, 1e5, ".2f"),
)

CAPTION = (
    "Per correct answer: every output token, second of the run and watt-hour a group used, wrong "
    "answers' included, divided by its correct answers. Answers are batched, so a group's share of the "
    "run's time and energy is its share of the output tokens; the run's time and energy cover the power "
    "sampling window, from the workload's start to the poll that saw it finish. Time to a correct answer "
    "is each correct answer's own, from LoadGen issuing its question to the answer, queueing behind "
    "other questions included."
)

IPW_CAPTION = (
    "Intelligence per watt is accuracy divided by the mean power drawn, and intelligence per joule "
    'accuracy divided by the mean energy per answer, as in Saad-Falcon et al., "Intelligence per Watt" '
    "(arXiv:2511.07885), whose IPW counts GPU power only. The paper measures one query at a time; this "
    "run is batched, so its mean power is the whole run's, shared by every dataset, and its values are "
    "not comparable with the paper's single-query ones."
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


def token_efficiency_rows(rows: Sequence[TokenEfficiency]) -> list[list[str]]:
    """One ``[measure, unit, value of each group...]`` row per :data:`MEASURES` entry."""
    table = []
    for name, unit, value_of, scale, spec in MEASURES:
        values = [value_of(row) for row in rows]
        table.append([name, unit, *(format_number(v * scale if v is not None else None, spec) for v in values)])
    return table


def report_token_efficiency(reporter, answers: Sequence[Answer], power: PowerSummary | None) -> None:
    """A table of each group's token efficiency, and every answer's, when the run graded its answers."""
    rows = run_efficiency(answers, power)
    if not rows:
        return
    headers = ["measure", "unit", *(row.group for row in rows)]
    reporter.table(headers, token_efficiency_rows(rows), title="Token efficiency", left={0, 1})
    reporter.note(CAPTION)
    reporter.note(IPW_CAPTION)

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
import json

import pytest

from production_test_framework.agentx.power import GpuReading, GpuSample, PowerSummary
from production_test_framework.reporting.token_efficiency import MEASURES, run_efficiency, token_efficiency_rows
from production_test_framework.token_efficiency import (
    ALL_GROUPS,
    Answer,
    TokenEfficiency,
    gpu_energy_joules,
    read_graded_answers,
    token_efficiency,
)
from production_test_framework.workload.mlperf_workload import BENCHMARKS

ANSWERS = [
    Answer(0, "aime25", True, 100),
    Answer(1, "aime25", False, 300),
    Answer(2, "gpqa", True, 50),
    Answer(3, "gpqa", True, 50),
]


def _sample(seconds: float, *watts: float | None) -> GpuSample:
    return GpuSample(seconds, tuple(GpuReading(i, power_w=w) for i, w in enumerate(watts)))


class TestTokenEfficiency:
    def test_each_group_then_all(self):
        rows = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=5000.0, server_joules=10000.0)
        assert [row.group for row in rows] == ["aime25", "gpqa", ALL_GROUPS]
        aime, gpqa, total = rows
        assert (aime.answers, aime.correct, aime.tokens, aime.correct_tokens) == (2, 1, 400, 100)
        assert (total.answers, total.correct, total.tokens) == (4, 3, 500)

    def test_time_and_energy_follow_the_token_share(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=5000.0)
        assert (aime.seconds, gpqa.seconds, total.seconds) == (80.0, 20.0, 100.0)
        assert (aime.gpu_joules, gpqa.gpu_joules) == (4000.0, 1000.0)
        assert aime.server_joules is None

    def test_per_correct_answer(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=7200.0, server_joules=14400.0)
        assert aime.tokens_per_correct == 400
        assert aime.wasted_token_share == 0.75
        assert aime.seconds_per_correct == 80.0
        assert total.gpu_wh_per_correct == 2 / 3
        assert gpqa.server_wh_per_correct == 0.4
        assert total.correct_per_gpu_wh == 1.5

    def test_one_group_gives_only_the_total(self):
        rows = token_efficiency([Answer(0, "gpqa", True, 10)])
        assert [row.group for row in rows] == [ALL_GROUPS]

    def test_time_to_a_correct_answer_takes_only_correct_timed_answers(self):
        answers = [
            *(Answer(i, "gpqa", True, 10, float(seconds)) for i, seconds in enumerate([10, 20, 30, 40, 50])),
            Answer(5, "gpqa", False, 10, 500.0),
            Answer(6, "gpqa", True, 10),
        ]
        [total] = token_efficiency(answers)
        assert total.correct_answer_seconds == (10.0, 20.0, 30.0, 40.0, 50.0)
        assert total.median_seconds_to_correct == 30.0
        assert total.p90_seconds_to_correct == 46.0

    def test_time_to_a_correct_answer_with_one_or_no_times(self):
        [one] = token_efficiency([Answer(0, "gpqa", True, 10, 7.0)])
        assert (one.median_seconds_to_correct, one.p90_seconds_to_correct) == (7.0, 7.0)
        [none] = token_efficiency([Answer(0, "gpqa", True, 10)])
        assert (none.median_seconds_to_correct, none.p90_seconds_to_correct) == (None, None)

    def test_no_answers(self):
        assert token_efficiency([]) == []

    def test_no_correct_answer_leaves_per_correct_empty(self):
        row = TokenEfficiency("x", answers=2, correct=0, tokens=10, correct_tokens=0, seconds=5.0, gpu_joules=9.0)
        assert row.accuracy == 0
        assert (row.tokens_per_correct, row.seconds_per_correct, row.gpu_wh_per_correct) == (None, None, None)
        assert row.correct_per_gpu_wh == 0


class TestGpuEnergy:
    def test_sums_gpus_and_integrates_over_time(self):
        timeline = [_sample(0.0, 100.0, 100.0), _sample(2.0, 200.0, 200.0), _sample(4.0, 200.0, 200.0)]
        assert gpu_energy_joules(timeline) == 300.0 * 2 + 400.0 * 2

    def test_skips_samples_without_readings(self):
        assert gpu_energy_joules([_sample(0.0, 50.0), _sample(1.0, None), _sample(2.0, 50.0)]) == 100.0

    def test_needs_two_samples(self):
        assert gpu_energy_joules([_sample(0.0, 50.0)]) is None


class TestReadGradedAnswers:
    def test_reads_detailed_results(self, tmp_path):
        path = tmp_path / "accuracy.json"
        detail = {"qsl_idx": 7, "dataset": "gpqa_diamond", "is_correct": True, "token_count": 812, "seq_id": 1}
        path.write_text(json.dumps({"summary": {}, "detailed_results": [detail]}))
        assert read_graded_answers(path) == [Answer(7, "gpqa_diamond", True, 812)]

    @pytest.mark.parametrize("content", ['{"summary": {}, "detailed_results": null}', "not json", "[1]"])
    def test_nothing_graded(self, tmp_path, content):
        path = tmp_path / "accuracy.json"
        path.write_text(content)
        assert read_graded_answers(path) == []

    def test_missing_file(self, tmp_path):
        assert read_graded_answers(tmp_path / "accuracy.json") == []

    def test_gpt_oss_evaluation_grades_each_answer(self):
        benchmark = BENCHMARKS["gpt-oss-120b"]
        assert benchmark.graded_answers == "accuracy.json"
        assert "--verbose" in benchmark.evaluation


class TestRunEfficiency:
    def test_uses_the_sampling_window(self):
        power = PowerSummary(timeline=[_sample(10.0, 100.0), _sample(110.0, 100.0)], server_avg_w=500.0)
        total = run_efficiency(ANSWERS, power)[-1]
        assert total.seconds == 100.0
        assert total.gpu_joules == 10000.0
        assert total.server_joules == 50000.0

    def test_without_power(self):
        total = run_efficiency(ANSWERS, None)[-1]
        assert (total.seconds, total.gpu_joules, total.server_joules) == (None, None, None)
        assert total.tokens_per_correct == 500 / 3

    def test_rows_are_measures_with_a_column_per_group(self):
        rows = token_efficiency_rows(run_efficiency(ANSWERS, None))
        assert [row[0] for row in rows] == [measure[0] for measure in MEASURES]
        by_name = {row[0]: row[1:] for row in rows}
        assert by_name["answers"] == ["", "2", "2", "4"]
        assert by_name["accuracy"] == ["%", "50.0", "100.0", "75.0"]
        assert by_name["output tokens / correct answer"] == ["tokens", "400", "50", "167"]
        assert by_name["GPU energy / correct answer"] == ["Wh", "-", "-", "-"]

    def test_intelligence_per_watt_rows_are_scaled(self):
        power = PowerSummary(timeline=[_sample(0.0, 200.0), _sample(100.0, 200.0)], server_avg_w=500.0)
        by_name = {row[0]: row[2:] for row in token_efficiency_rows(run_efficiency(ANSWERS, power))}
        assert by_name["GPU power, mean of the run"][-1] == "200"
        assert by_name["intelligence per watt, GPU (IPW)"][-1] == "3.75"
        assert by_name["intelligence per joule, GPU (IPJ)"][-1] == "15.00"
        assert by_name["intelligence per watt, server"][-1] == "1.50"


class TestIntelligencePerWatt:
    def test_ipw_divides_accuracy_by_the_run_mean_power(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=20000.0, server_joules=50000.0)
        assert (total.gpu_watts, total.server_watts) == (200.0, 500.0)
        assert (aime.gpu_watts, gpqa.gpu_watts) == (200.0, 200.0)
        assert total.gpu_ipw == 0.75 / 200
        assert aime.gpu_ipw == 0.5 / 200
        assert total.server_ipw == 0.75 / 500

    def test_ipj_divides_accuracy_by_the_energy_per_answer(self):
        aime, gpqa, total = token_efficiency(ANSWERS, seconds=100.0, gpu_joules=20000.0, server_joules=50000.0)
        assert total.gpu_ipj == 0.75 / 5000
        assert aime.gpu_ipj == 0.5 / 8000
        assert gpqa.gpu_ipj == 1.0 / 2000
        assert total.server_ipj == 0.75 / 12500

    def test_without_power_there_is_none(self):
        [total] = token_efficiency([Answer(0, "gpqa", True, 10)], seconds=10.0)
        assert (total.gpu_ipw, total.gpu_ipj, total.server_ipw, total.server_ipj) == (None, None, None, None)

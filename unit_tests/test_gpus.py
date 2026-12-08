# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the GPU vendors and the amd-smi helpers."""

from unittest.mock import patch

import pytest

from production_test_framework.gpus import AmdSmiError, amd_smi_json, amd_smi_number, parse_amd_smi_json, smi_number
from production_test_framework.ssh import CommandResult

TWO_GPUS = '{"gpu_data": [{"gpu": 0}, {"gpu": 1}]}'


def _local(result: CommandResult):
    return patch("production_test_framework.host.run_command", return_value=result)


class TestParseAmdSmiJson:
    def test_gpu_data_wrapper(self):
        assert parse_amd_smi_json(TWO_GPUS) == [{"gpu": 0}, {"gpu": 1}]

    def test_bare_list_after_a_warning(self):
        assert parse_amd_smi_json('WARNING: x\n[{"gpu": 0}]') == [{"gpu": 0}]

    @pytest.mark.parametrize("text", ["", "amd-smi: no devices", '{"other": 1}'])
    def test_no_gpu_list_raises(self, text):
        with pytest.raises(ValueError):
            parse_amd_smi_json(text)


class TestAmdSmiJson:
    def test_runs_here_with_json(self):
        with _local(CommandResult(0, TWO_GPUS, "")) as run:
            assert amd_smi_json(None, "static", "--asic") == [{"gpu": 0}, {"gpu": 1}]
        assert run.call_args.args[0] == ["amd-smi", "static", "--asic", "--json"]

    def test_failure_names_the_command(self):
        with _local(CommandResult(1, "", "amdgpu not loaded")), pytest.raises(AmdSmiError) as exc:
            amd_smi_json(None, "metric", "--power")
        assert (exc.value.command, exc.value.reason) == ("amd-smi metric --power --json", "amdgpu not loaded")

    def test_unparsable_output_is_an_amd_smi_error(self):
        with _local(CommandResult(0, "no JSON here", "")), pytest.raises(AmdSmiError, match="no JSON"):
            amd_smi_json(None, "static")


class TestSmiNumber:
    @pytest.mark.parametrize(
        ("value", "number"),
        [
            ({"value": 300, "unit": "W"}, 300.0),
            ("300 W", 300.0),
            (95, 95.0),
            (" 45.67", 45.67),
            ("1.5e+03", 1500.0),
            ("N/A", None),
            ("[N/A]", None),
            (".", None),
            (None, None),
        ],
    )
    def test_reads_each_form(self, value, number):
        assert smi_number(value) == number

    def test_the_amd_smi_name_still_works(self):
        assert amd_smi_number is smi_number

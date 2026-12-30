# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the GPU vendors and the amd-smi helpers."""

from pathlib import Path
from unittest.mock import patch

import pytest

from production_test_framework import gpus
from production_test_framework.gpus import (
    AMD,
    NVIDIA,
    AmdSmiError,
    GpuDevice,
    GpuLink,
    GpuVendor,
    amd_smi_json,
    amd_smi_number,
    driver_version,
    gpu_links,
    parse_amd_smi_driver,
    parse_amd_smi_json,
    parse_amd_smi_topology,
    parse_nvidia_smi_driver,
    parse_nvidia_smi_topology,
    smi_number,
)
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


NVIDIA_CSV = """\
0, NVIDIA H100 80GB HBM3, 81559, 00000000:18:00.0
1, NVIDIA H100 80GB HBM3, 81559, 00000000:2A:00.0
"""

AMD_STATIC = [
    {
        "gpu": 0,
        "asic": {"market_name": "AMD Instinct MI300X", "vendor_id": "0x1002"},
        "bus": {"bdf": "0000:05:00.0"},
        "vram": {"type": "HBM", "size": {"value": 196592, "unit": "MB"}},
    },
    {
        "gpu": 1,
        "asic": {"market_name": "AMD Instinct MI300X"},
        "bus": {"bdf": "0000:26:00.0"},
        "vram": {"size": "196592 MB"},
    },
]

ROCM_SMI = """WARNING: something
{"card0": {"PCI Bus": "0000:05:00.0", "VRAM Total Memory (B)": "206141652992", "Card Series": "AMD Instinct MI210"},
 "system": {"Driver version": "6.7.0"}}
"""

LSPCI = (Path(__file__).parent / "fixtures" / "discovery" / "lspci.txt").read_text()


class TestNormalizePciAddress:
    @pytest.mark.parametrize(
        ("address", "normalized"),
        [("00000000:18:00.0", "0000:18:00.0"), ("0000:2A:00.0", "0000:2a:00.0"), ("18:00.0", "0000:18:00.0")],
    )
    def test_spellings(self, address, normalized):
        assert gpus.normalize_pci_address(address) == normalized

    def test_not_an_address(self):
        assert gpus.normalize_pci_address("N/A") is None


class TestParseDriverVersions:
    def test_version_command(self):
        text = "NVIDIA-SMI version  : 550.54.15\nNVML version        : 550.54\nDRIVER version      : 550.54.15\n"
        text += "CUDA Version        : 12.4\n"
        assert gpus.parse_driver_versions(text) == {
            "nvidia-smi": "550.54.15",
            "NVML": "550.54",
            "driver": "550.54.15",
            "CUDA": "12.4",
        }

    def test_header(self):
        text = "| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4 |"
        assert gpus.parse_driver_versions(text) == {"driver": "550.54.15", "CUDA": "12.4"}


class TestVersionParsers:
    def test_kmd_version(self):
        text = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.54.15  Release Build"
        assert gpus.parse_kmd_version(text) == "550.54.15"
        assert gpus.parse_kmd_version("") is None

    def test_amd_smi_versions(self):
        text = "AMDSMI Tool: 24.5.1+c5106a9 | AMDSMI Library version: 24.5.2.0 | ROCm version: N/A"
        assert gpus.parse_amd_smi_versions(text) == {"amd-smi": "24.5.1+c5106a9"}


class TestVendorParsers:
    def test_nvidia_csv(self):
        assert gpus.parse_nvidia_smi_csv(NVIDIA_CSV + "No devices were found\n") == [
            GpuDevice("nvidia", "NVIDIA H100 80GB HBM3", "0000:18:00.0", 81559, 0),
            GpuDevice("nvidia", "NVIDIA H100 80GB HBM3", "0000:2a:00.0", 81559, 1),
        ]

    def test_nvidia_csv_without_bus_id_and_with_units(self):
        assert gpus.parse_nvidia_smi_csv("0, NVIDIA A100-SXM4-40GB, 40960 MiB") == [
            GpuDevice("nvidia", "NVIDIA A100-SXM4-40GB", None, 40960, 0)
        ]

    def test_amd_smi_both_size_spellings(self):
        assert gpus.parse_amd_smi_gpus(AMD_STATIC) == [
            GpuDevice("amd", "AMD Instinct MI300X", "0000:05:00.0", 196592, 0),
            GpuDevice("amd", "AMD Instinct MI300X", "0000:26:00.0", 196592, 1),
        ]

    def test_amd_smi_unreadable_sections(self):
        entries = [{"gpu": 0, "asic": "N/A", "bus": {"bdf": "0000:05:00.0"}, "vram": "N/A"}, "N/A"]
        assert gpus.parse_amd_smi_gpus(entries) == [GpuDevice("amd", "AMD GPU", "0000:05:00.0", None, 0)]

    def test_rocm_smi(self):
        assert gpus.parse_rocm_smi_gpus(ROCM_SMI) == [GpuDevice("amd", "AMD Instinct MI210", "0000:05:00.0", 196592, 0)]

    @pytest.mark.parametrize("text", ["", "rocm-smi: command not found", "{not json"])
    def test_rocm_smi_nothing(self, text):
        assert gpus.parse_rocm_smi_gpus(text) == []

    def test_lspci_keeps_only_gpus(self):
        assert gpus.parse_lspci_gpus(LSPCI) == [
            GpuDevice("amd", "Instinct MI300X", "0000:05:00.0"),
            GpuDevice("nvidia", "H100 SXM5 80GB", "0000:18:00.0"),
            GpuDevice("nvidia", "H100 SXM5 80GB", "0000:2a:00.0"),
        ]


class TestMergeGpuDevices:
    def test_tool_output_replaces_baseline(self):
        merged = gpus.merge_gpu_devices(gpus.parse_lspci_gpus(LSPCI), gpus.parse_nvidia_smi_csv(NVIDIA_CSV))
        assert [(d.vendor, d.model, d.vram_mib, d.index) for d in merged] == [
            ("amd", "Instinct MI300X", None, 0),
            ("nvidia", "NVIDIA H100 80GB HBM3", 81559, 0),
            ("nvidia", "NVIDIA H100 80GB HBM3", 81559, 1),
        ]

    def test_mixed_host_and_a_gpu_the_tool_missed(self):
        baseline = gpus.parse_lspci_gpus(LSPCI)
        nvidia = gpus.parse_nvidia_smi_csv(NVIDIA_CSV.splitlines()[0])
        amd = gpus.parse_amd_smi_gpus(AMD_STATIC[:1])
        merged = gpus.merge_gpu_devices(baseline, nvidia, amd)
        assert [(d.vendor, d.pci_bus_id, d.vram_mib, d.index) for d in merged] == [
            ("amd", "0000:05:00.0", 196592, 0),
            ("nvidia", "0000:18:00.0", 81559, 0),
            ("nvidia", "0000:2a:00.0", None, 1),
        ]

    def test_without_bus_ids(self):
        merged = gpus.merge_gpu_devices([], [GpuDevice("nvidia", "x", vram_mib=1)])
        assert merged == [GpuDevice("nvidia", "x", None, 1, 0)]


NVIDIA_PCIE_TOPOLOGY = (
    "\t\x1b[4mGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tPIX\tPXB\t0-15,32-47\t0\t\tN/A\n"
    "GPU1\tPIX\t X \tPXB\t0-15,32-47\t0\t\tN/A\n"
    "NIC0\tPXB\tPXB\t X \t\t\t\t\n"
    "\nLegend:\n\n  X    = Self\n  PIX  = Connection traversing at most a single PCIe bridge\n"
)
NVIDIA_NVLINK_TOPOLOGY = (
    "\tGPU0\tGPU1\tGPU2\tCPU Affinity\n"
    "GPU0\t X \tNV18\tSYS\t0-55\n"
    "GPU1\tNV18\t X \tSYS\t0-55\n"
    "GPU2\tSYS\tSYS\t X \t56-111\n"
)


class TestGpuTopology:
    def test_nvidia_pcie_matrix_skips_nics_and_the_legend(self):
        assert parse_nvidia_smi_topology(NVIDIA_PCIE_TOPOLOGY) == [GpuLink(0, 1, "PIX"), GpuLink(1, 0, "PIX")]

    def test_nvidia_nvlink_and_sockets(self):
        links = parse_nvidia_smi_topology(NVIDIA_NVLINK_TOPOLOGY)
        assert GpuLink(0, 1, "NV18") in links and GpuLink(2, 0, "SYS") in links and len(links) == 6

    def test_nvidia_matrix_with_its_leading_tab_stripped(self):
        assert parse_nvidia_smi_topology(NVIDIA_PCIE_TOPOLOGY.lstrip()) == [GpuLink(0, 1, "PIX"), GpuLink(1, 0, "PIX")]

    @pytest.mark.parametrize("text", ["", "No devices were found", "Failed to initialize NVML"])
    def test_nvidia_without_a_matrix(self, text):
        assert parse_nvidia_smi_topology(text) == []

    def test_amd_links_lists(self):
        entries = [
            {
                "gpu": 0,
                "links": [
                    {"gpu": 0, "link_type": "SELF", "num_hops": 0},
                    {"gpu": 1, "link_type": "XGMI", "num_hops": 1},
                ],
            },
            {"gpu": 1, "links": [{"gpu": 0, "link_type": "PCIE", "num_hops": 2}]},
        ]
        assert parse_amd_smi_topology(entries) == [GpuLink(0, 1, "XGMI", 1), GpuLink(1, 0, "PCIE", 2)]

    def test_amd_keyed_by_gpu(self):
        entries = [
            {
                "gpu": 0,
                "link_type": {"gpu_0": "SELF", "gpu_1": "XGMI", "gpu_2": "N/A"},
                "hops": {"gpu_0": 0, "gpu_1": 1},
            }
        ]
        assert parse_amd_smi_topology(entries) == [GpuLink(0, 1, "XGMI", 1)]

    def test_amd_unreadable(self):
        assert parse_amd_smi_topology([{"gpu": 0, "link_type": "N/A"}, {"gpu": "N/A"}]) == []

    def test_probe_runs_the_vendor_tool(self):
        with _local(CommandResult(0, NVIDIA_PCIE_TOPOLOGY, "")) as run:
            assert len(gpu_links(None, NVIDIA)) == 2
        assert run.call_args.args[0] == ["nvidia-smi", "topo", "-m"]
        amd = '{"gpu_data": [{"gpu": 0, "links": [{"gpu": 1, "link_type": "XGMI", "num_hops": 1}]}]}'
        with _local(CommandResult(0, amd, "")) as run:
            assert gpu_links(None, AMD) == [GpuLink(0, 1, "XGMI", 1)]
        assert run.call_args.args[0] == ["amd-smi", "topology", "--json"]

    def test_probe_gives_nothing_when_the_tool_fails(self):
        with _local(CommandResult(1, "", "not found")):
            assert gpu_links(None, NVIDIA) == [] and gpu_links(None, AMD) == []
        assert gpu_links(None, GpuVendor("Other", "other-smi")) == []


class TestDriverVersion:
    def test_nvidia(self):
        assert parse_nvidia_smi_driver("620.70.06\n620.70.06\n") == "620.70.06"
        assert parse_nvidia_smi_driver("[N/A]\n") is None and parse_nvidia_smi_driver("") is None

    def test_amd(self):
        assert parse_amd_smi_driver([{"gpu": 0, "driver": {"name": "amdgpu", "version": "6.12.12"}}]) == "6.12.12"
        assert parse_amd_smi_driver([{"gpu": 0, "driver": "6.8.5"}]) == "6.8.5"
        assert parse_amd_smi_driver([{"gpu": 0, "driver": {"name": "amdgpu", "version": "N/A"}}, {"gpu": 1}]) is None

    def test_probe_runs_the_vendor_tool(self):
        with _local(CommandResult(0, "620.70.06\n", "")) as run:
            assert driver_version(None, NVIDIA) == "620.70.06"
        assert run.call_args.args[0] == ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        amd = '{"gpu_data": [{"gpu": 0, "driver": {"name": "amdgpu", "version": "6.12.12"}}]}'
        with _local(CommandResult(0, amd, "")) as run:
            assert driver_version(None, AMD) == "6.12.12"
        assert run.call_args.args[0] == ["amd-smi", "static", "--driver", "--json"]

    def test_probe_gives_nothing_when_the_tool_fails(self):
        with _local(CommandResult(1, "", "not found")):
            assert driver_version(None, NVIDIA) is None and driver_version(None, AMD) is None
        assert driver_version(None, GpuVendor("Other", "other-smi")) is None

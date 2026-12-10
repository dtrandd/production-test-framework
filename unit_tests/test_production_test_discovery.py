# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the production test's discovery: probe output, parsers, classification, switches, topology."""

import json
from pathlib import Path

import pytest

from production_test_framework.cluster_config import Switch
from production_test_framework.production_test.discovery import network, parsers, probe, seeds, switches, topology
from production_test_framework.production_test.discovery.network import Role
from production_test_framework.switch.models import MacEntry, NetworkSwitchStatus, Port

FIXTURES = Path(__file__).parent / "fixtures" / "discovery"


def _sections(name: str) -> dict[str, str]:
    return probe.split_sections((FIXTURES / f"probe_{name}_host.txt").read_text())


@pytest.fixture(scope="module")
def nvidia_host() -> parsers.HostFacts:
    return parsers.parse_host_facts("198.51.100.21", _sections("nvidia"))


@pytest.fixture(scope="module")
def amd_host() -> parsers.HostFacts:
    return parsers.parse_host_facts("198.51.100.22", _sections("amd"))


class TestProbe:
    def test_script_prints_every_section(self):
        names = [name for name, _ in probe._SECTIONS]
        assert len(names) == len(set(names))
        for name in names:
            assert f"echo '==={name}==='" in probe.PROBE_SCRIPT
        assert probe.PROBE_SCRIPT.endswith("exit 0")

    def test_split_sections(self):
        assert probe.split_sections("noise\n===A===\none\n two \n===B===\n===C===\nthree\n") == {
            "A": "one\n two",
            "B": "",
            "C": "three",
        }

    def test_failed_ssh_gives_no_sections(self):
        class Unreachable:
            def shell(self, script, timeout):
                return probe.CommandResult(255, "", "ssh: connect to host x port 22: Connection refused")

        sections, result = probe.probe_host(Unreachable())
        assert sections == {}
        assert result.returncode == 255


class TestNvidiaHost:
    def test_identity_and_hardware(self, nvidia_host):
        assert (nvidia_host.hostname, nvidia_host.ssh_address) == ("gpu-node-01", "198.51.100.21")
        assert nvidia_host.cpu == parsers.CpuInfo("Intel(R) Xeon(R) Platinum 8480+", "GenuineIntel", 2, 56, 224, 3800.0)
        assert nvidia_host.memory_gib == 2015.5
        assert [(g.vendor, g.model, g.vram_mib, g.pci_bus_id) for g in nvidia_host.gpus] == [
            ("nvidia", "NVIDIA H100 80GB HBM3", 81559, "0000:18:00.0"),
            ("nvidia", "NVIDIA H100 80GB HBM3", 81559, "0000:2a:00.0"),
        ]
        assert nvidia_host.bmc_address == "192.0.2.121"
        assert nvidia_host.warnings == ()

    def test_software(self, nvidia_host):
        assert nvidia_host.software == {
            "os": "Ubuntu 22.04.4 LTS",
            "kernel": "5.15.0-105-generic",
            "gpuDriver": "550.54.15",
            "cuda": "12.4.1",
            "nccl": "2.21.5",
            "cudnn": "9.1.0.70",
            "amdgpuDriver": None,
            "rocm": None,
            "hip": None,
            "rccl": None,
            "ofed": "MLNX_OFED_LINUX-24.04-0.6.6.0",
            "rdmaCore": "2307mlnx47",
            "containerRuntime": "docker 26.1.3",
            "nvidiaContainerToolkit": "1.15.0",
            "amdContainerToolkit": None,
            "fabricManager": "550.54.15",
            "dcgm": "3.3.5",
        }

    def test_interfaces(self, nvidia_host):
        ens1 = nvidia_host.interface("ens1f0np0")
        assert (ens1.mac, ens1.addresses, ens1.speed_mbps, ens1.physical, ens1.rdma_device) == (
            "02:00:00:00:01:10",
            ("203.0.113.21/24",),
            400000,
            True,
            "mlx5_0",
        )
        assert nvidia_host.interface("ib0").mac is None
        assert nvidia_host.interface("eno2").speed_mbps is None
        assert nvidia_host.default_routes == (("eno1", "198.51.100.1"),)

    def test_link_states(self, nvidia_host):
        links = {name: nvidia_host.interface(name).link for name in ("eno1", "eno2", "ens2f0np0")}
        assert links == {
            "eno1": parsers.LinkState.UP,
            "eno2": parsers.LinkState.ADMIN_DOWN,
            "ens2f0np0": parsers.LinkState.NO_CARRIER,
        }

    def test_lldp(self, nvidia_host):
        assert nvidia_host.lldp[0] == parsers.LldpLink(
            "eno1",
            "mgmt-sw-01",
            "swp21",
            "02:00:00:00:aa:01",
            "198.51.100.2",
            "Cumulus Linux version 5.9.1 running on Mellanox Technologies Ltd. MSN2201",
        )
        assert (nvidia_host.lldp[1].switch_name, nvidia_host.lldp[1].switch_port) == ("leaf-01", "Ethernet1/1")


class TestAmdHost:
    def test_hardware(self, amd_host):
        assert amd_host.cpu.model == "AMD EPYC 9654 96-Core Processor"
        assert amd_host.memory_gib == 1511.5
        assert [(g.model, g.vram_mib, g.index) for g in amd_host.gpus] == [
            ("AMD Instinct MI300X", 196592, 0),
            ("AMD Instinct MI300X", 196592, 1),
            ("Instinct MI300X", None, 2),
        ]

    def test_gpu_missing_from_amd_smi_is_a_warning(self, amd_host):
        assert amd_host.warnings == ("1 GPU(s) seen only on the PCI bus; their driver did not report them",)

    def test_software(self, amd_host):
        software = amd_host.software
        assert (software["amdgpuDriver"], software["rocm"], software["hip"], software["rccl"]) == (
            "6.7.0",
            "6.1.2",
            "6.1.40093",
            "2.18.6.60102",
        )
        assert (software["gpuDriver"], software["cuda"], software["nccl"]) == (None, None, None)
        assert software["containerRuntime"] == "containerd 1.7.12"
        assert software["amdContainerToolkit"] == "1.0.0"

    def test_no_bmc_and_no_lldp(self, amd_host):
        assert (amd_host.bmc_address, amd_host.lldp) == (None, ())


class TestParsers:
    def test_net_sysfs_skips_malformed_lines(self):
        assert parsers._parse_net_sysfs("eth0 100000 phys\nbroken\nlo - virt") == {
            "eth0": (100000, True),
            "lo": (None, False),
        }

    def test_link_state_unknown_without_flags(self):
        assert parsers.parse_ip_addr('[{"ifname": "eth0", "link_type": "ether"}]')[0].link is None

    def test_plain_lscpu(self):
        cpu = parsers.parse_lscpu("Architecture: aarch64\nCPU(s): 72\nVendor ID: ARM\nModel name: Neoverse-V2\n")
        assert cpu == parsers.CpuInfo("Neoverse-V2", "ARM", None, None, 72, None)

    def test_lscpu_without_model_name(self):
        text = json.dumps({"lscpu": [{"field": "Vendor ID:", "data": "ARM"}, {"field": "Model name:", "data": "-"}]})
        assert parsers.parse_lscpu(text).model == "ARM CPU"

    @pytest.mark.parametrize(
        ("hostname", "target", "expected"),
        [
            ("gpu-node-01.example.com", "192.0.2.5", "gpu-node-01"),
            ("", "root@192.0.2.5", "192.0.2.5"),
            ("", "gpu-node-02.example.com", "gpu-node-02"),
        ],
    )
    def test_hostname(self, hostname, target, expected):
        assert parsers.parse_host_facts(target, {"HOSTNAME": hostname}).hostname == expected

    @pytest.mark.parametrize("text", ["", "not json", "[]"])
    def test_empty_ip_output(self, text):
        assert parsers.parse_ip_addr(text) == []

    def test_lldp_single_interface_without_system_name(self):
        text = json.dumps(
            {
                "lldp": {
                    "interface": {
                        "eth0": {
                            "chassis": {"id": {"type": "mac", "value": "02:00:00:00:cc:01"}},
                            "port": {"id": {"type": "ifname", "value": "Ethernet7"}},
                        }
                    }
                }
            }
        )
        assert parsers.parse_lldpctl(text) == [
            parsers.LldpLink("eth0", None, "Ethernet7", "02:00:00:00:cc:01", None, None)
        ]

    @pytest.mark.parametrize(
        ("text", "address"),
        [("IP Address : 192.0.2.9", "192.0.2.9"), ("IP Address : 0.0.0.0", None), ("", None)],
    )
    def test_bmc_address(self, text, address):
        assert parsers.parse_bmc_address(text) == address

    def test_versions_from_packages_and_sonames(self):
        software = parsers.parse_software(
            {
                "PACKAGES": "ii libnccl2 2.19.3-1+cuda12.3\nii nvidia-fabricmanager-535 535.161.08-1",
                "LDCONFIG": "\tlibcudnn.so.8 (libc6,x86-64) => /usr/lib/libcudnn.so.8",
                "NVCC": "Cuda compilation tools, release 12.3, V12.3.107",
                "NVIDIA_PROC": "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.161.08  Release Build",
            }
        )
        assert (software["nccl"], software["cudnn"], software["cuda"]) == ("2.19.3", "8", "12.3.107")
        assert (software["gpuDriver"], software["fabricManager"]) == ("535.161.08", "535.161.08")

    def test_nothing_installed(self):
        software = parsers.parse_software({})
        assert set(software.values()) == {None}


class TestClassification:
    def test_nvidia_host(self, nvidia_host):
        roles = {c.interface.name: c.role for c in network.classify_interfaces(nvidia_host)}
        assert roles == {
            "eno1": Role.FRONTEND,
            "eno2": Role.UNCLASSIFIED,
            "ens1f0np0": Role.BACKEND,
            "ens2f0np0": Role.BACKEND,
            "ib0": Role.BACKEND,
        }

    def test_bond_members_are_left_out(self, amd_host):
        roles = {c.interface.name: c.role for c in network.classify_interfaces(amd_host)}
        assert roles == {"bond0": Role.FRONTEND, "ens10np0": Role.BACKEND}

    def test_configured_cidrs_win(self, nvidia_host):
        classified = network.classify_interfaces(
            nvidia_host, frontend_cidrs=["203.0.113.0/24"], backend_cidrs=["198.51.100.0/24"]
        )
        roles = {c.interface.name: c.role for c in classified}
        assert (roles["ens1f0np0"], roles["eno1"]) == (Role.FRONTEND, Role.BACKEND)

    def test_inventory_macs_beat_heuristics(self, nvidia_host):
        classified = network.classify_interfaces(nvidia_host, backend_macs=["02:00:00:00:01:02"])
        assert {c.interface.name: c.role for c in classified}["eno2"] is Role.BACKEND

    def test_links_down(self, nvidia_host):
        down = network.links_down(network.classify_interfaces(nvidia_host))
        assert [(item.interface.name, item.role) for item in down] == [("ens2f0np0", Role.BACKEND)]

    def test_subnets(self, nvidia_host, amd_host):
        classified = network.classify_interfaces(nvidia_host) + network.classify_interfaces(amd_host)
        found, notes = network.subnets(classified)
        assert found == {"192.0.2.0/24": "backend", "198.51.100.0/24": "frontend", "203.0.113.0/24": "backend"}
        assert notes == []

    def test_subnet_with_mixed_roles(self, nvidia_host):
        classified = network.classify_interfaces(nvidia_host, frontend_cidrs=["203.0.113.21/32"])
        classified += network.classify_interfaces(nvidia_host)
        found, notes = network.subnets(classified)
        assert found["203.0.113.0/24"] == "other"
        assert "backend, frontend" in notes[0]


STATUS = NetworkSwitchStatus("1d", "leaf-02", "Spectrum", "MSN2201", "MT0001", "13.2010.1234", "5.9.1")


def _switch(name: str, ip: str) -> Switch:
    return Switch(name=name, type="nvidia-cumulus", ip=ip, username="u", password="p")


class TestSwitches:
    def test_links_from_lldp(self, nvidia_host, amd_host):
        links, found = switches.links_from_lldp([nvidia_host, amd_host])
        assert [(link.host, link.interface, link.switch, link.port) for link in links] == [
            ("gpu-node-01", "eno1", "mgmt-sw-01", "swp21"),
            ("gpu-node-01", "ens1f0np0", "leaf-01", "Ethernet1/1"),
        ]
        assert found["mgmt-sw-01"] == switches.DiscoveredSwitch(
            "mgmt-sw-01",
            "198.51.100.2",
            "nvidia-cumulus",
            "Cumulus Linux version 5.9.1 running on Mellanox Technologies Ltd. MSN2201",
        )
        assert found["leaf-01"].type == "arista-eos"

    @pytest.mark.parametrize(
        ("description", "switch_type"),
        [("Cisco Nexus Operating System (NX-OS) Software", "cisco-nxos"), ("Linux 6.1", None), (None, None)],
    )
    def test_guess_type(self, description, switch_type):
        assert switches.guess_switch_type(description) == switch_type

    def test_read_switches(self, amd_host):
        closed = []

        class FakeSwitch:
            def close(self):
                closed.append(self)

            ports = [Port("swp1", True, True), Port("swp5", True, False)]
            status = STATUS

            mac_table = [
                MacEntry("02:00:00:00:02:10", "swp5"),
                MacEntry("02:00:00:00:02:10", "swp64"),
                MacEntry("02:00:00:00:99:99", "swp64"),
                MacEntry("02:00:00:00:02:01", "swp1"),
            ]

        def factory(kind, ip, user, password):
            if ip == "198.51.100.5":
                raise ConnectionError("unreachable")
            return FakeSwitch()

        credentials = [_switch("leaf-02", "198.51.100.4"), _switch("leaf-03", "198.51.100.5")]
        readout = switches.read_switches([amd_host], credentials, factory)
        assert [(link.interface, link.port, link.source) for link in readout.links] == [
            ("bond0", "swp1", "mac-table"),
            ("ens10np0", "swp5", "mac-table"),
        ]
        assert readout.ports == {
            ("leaf-02", "swp1"): Port("swp1", True, True),
            ("leaf-02", "swp5"): Port("swp5", True, False),
        }
        assert readout.status == {"leaf-02": STATUS}
        assert readout.notes == ["switch leaf-03: MAC table not read (ConnectionError)"]
        assert len(closed) == 1

    def test_port_states_and_status_failing_keep_the_mac_table(self, amd_host):
        class FakeSwitch:
            mac_table = [MacEntry("02:00:00:00:02:10", "swp5")]

            @property
            def ports(self):
                raise TimeoutError("slow")

            @property
            def status(self):
                raise KeyError("version")

            def close(self):
                pass

        readout = switches.read_switches([amd_host], [_switch("leaf-02", "198.51.100.4")], lambda *a: FakeSwitch())
        assert [link.port for link in readout.links] == ["swp5"]
        assert (readout.ports, readout.status) == ({}, {})
        assert readout.notes == [
            "switch leaf-02: port states not read (TimeoutError)",
            "switch leaf-02: status not read (KeyError)",
        ]

    @pytest.mark.parametrize(
        ("port", "state"),
        [
            (None, None),
            (Port("swp1"), None),
            (Port("swp1", True, True), "up"),
            (Port("swp1", True, False), "down"),
            (Port("swp1", False, False), "admin down"),
            (Port("swp1", False, None), "admin down"),
        ],
    )
    def test_port_state(self, port, state):
        assert switches.port_state(port) == state

    def test_mac_tables_place_a_nic_on_one_switch(self, amd_host):
        uplink = [MacEntry(f"02:00:00:00:77:{i:02x}", "swp1") for i in range(10)]
        tables = {
            "198.51.100.6": [*uplink, MacEntry("02:00:00:00:02:10", "swp1")],
            "198.51.100.4": [MacEntry("02:00:00:00:02:10", "swp5")],
        }

        def factory(kind, ip, user, password):
            return type("FakeSwitch", (), {"mac_table": tables[ip], "close": lambda self: None})()

        credentials = [_switch("spine-01", "198.51.100.6"), _switch("leaf-02", "198.51.100.4")]
        links = switches.read_switches([amd_host], credentials, factory).links
        assert [(link.interface, link.switch, link.port) for link in links] == [("ens10np0", "leaf-02", "swp5")]


class TestTopology:
    LINKS = [
        switches.SwitchLink("gpu-node-01", "eno1", None, "mgmt-sw-01", "swp21", "lldp"),
        switches.SwitchLink("gpu-node-01", "ens1f0np0", None, "leaf-01", "Ethernet1/1", "lldp"),
    ]

    def test_dot(self):
        dot = topology.to_dot(self.LINKS)
        assert dot.startswith("graph topology {")
        assert '"host:gpu-node-01" -- "switch:leaf-01" [label="ens1f0np0 - Ethernet1/1"];' in dot

    def test_mermaid(self):
        mermaid = topology.to_mermaid(self.LINKS)
        assert 'h_gpu_node_01 ---|"eno1 - swp21"| s_mgmt_sw_01' in mermaid


class TestSeeds:
    def test_inventory_addresses(self):
        inventory = {
            "machines": [
                {"provisioning": {"ip": "198.51.100.21", "hostname": "a"}},
                {"provisioning": {"ip": "CHANGEME", "hostname": "b"}},
                {"provisioning": {}},
            ]
        }
        assert seeds.inventory_addresses(inventory) == ["198.51.100.21", "b"]

    def test_sweep(self):
        answered = {"192.0.2.2", "192.0.2.5"}
        found = seeds.sweep(["192.0.2.0/29"], check=lambda address, port, timeout: address in answered)
        assert found == ["192.0.2.2", "192.0.2.5"]

    def test_sweep_refuses_huge_networks(self, monkeypatch):
        monkeypatch.setattr(seeds, "MAX_SWEEP_ADDRESSES", 256)
        with pytest.raises(ValueError, match="refusing to sweep 512"):
            seeds.sweep(["192.0.2.0/24", "198.51.100.0/24"], check=lambda *a, **k: False)

    @pytest.mark.parametrize(
        ("address", "user", "target"),
        [("192.0.2.1", "ops", "ops@192.0.2.1"), ("root@192.0.2.1", "ops", "root@192.0.2.1"), ("a", None, "a")],
    )
    def test_ssh_target(self, address, user, target):
        assert seeds.ssh_target(address, user) == target

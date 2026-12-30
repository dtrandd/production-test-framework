# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for writing discovery results as a cluster configuration file."""

from pathlib import Path

import pytest
import yaml

from production_test_framework.cluster_config import PLACEHOLDER, load_cluster_config, parse_cluster_config
from production_test_framework.production_test.discovery import inventory, network, parsers, probe, switches

FIXTURES = Path(__file__).parent / "fixtures" / "discovery"


def _facts(name: str, target: str) -> parsers.HostFacts:
    return parsers.parse_host_facts(target, probe.split_sections((FIXTURES / f"probe_{name}_host.txt").read_text()))


@pytest.fixture(scope="module")
def hosts() -> list[parsers.HostFacts]:
    return [_facts("nvidia", "198.51.100.21"), _facts("amd", "198.51.100.22")]


def _draft(hosts, existing=None) -> inventory.InventoryDraft:
    classified = {h.hostname: network.classify_interfaces(h) for h in hosts}
    found_subnets, _ = network.subnets(c for items in classified.values() for c in items)
    links, found_switches = switches.links_from_lldp(hosts)
    return inventory.build_inventory(hosts, classified, links, found_switches, found_subnets, existing)


def _fill(value):
    """Replace placeholders the way a person reviewing the file would."""
    if isinstance(value, dict):
        filled = {k: _fill(v) for k, v in value.items()}
        if filled.get("type") == PLACEHOLDER:
            filled["type"] = "arista-eos"
        if filled.get("host") == PLACEHOLDER:
            filled["host"] = "192.0.2.122"
        if filled.get("address") == PLACEHOLDER:
            filled["address"] = "203.0.113.31/24"
        return {k: ("filled" if v == PLACEHOLDER else v) for k, v in filled.items()}
    if isinstance(value, list):
        return [_fill(v) for v in value]
    return value


class TestBuild:
    def test_machines(self, hosts):
        data = _draft(hosts).data
        node1, node2 = data["machines"]
        assert node1["provisioning"] == {
            "hostname": "gpu-node-01",
            "mac": "02:00:00:00:01:01",
            "ip": "198.51.100.21",
            "gateway": "198.51.100.1",
            "netmask": "255.255.255.0",
        }
        assert node1["bmc"] == {"host": "192.0.2.121", "username": PLACEHOLDER, "password": PLACEHOLDER}
        assert node1["frontendInterfaces"] == [
            {
                "mac": "02:00:00:00:01:01",
                "address": "198.51.100.21/24",
                "interface": "eno1",
                "speedMbps": 25000,
                "switch": {"name": "mgmt-sw-01", "port": "swp21"},
            }
        ]
        assert [(b["interface"], b["address"]) for b in node1["backendInterfaces"]] == [
            ("ens1f0np0", "203.0.113.21/24"),
            ("ens2f0np0", PLACEHOLDER),
        ]
        assert node1["hardware"]["gpus"][0] == {
            "index": 0,
            "vendor": "nvidia",
            "model": "NVIDIA H100 80GB HBM3",
            "vramMib": 81559,
            "pciBusId": "0000:18:00.0",
        }
        assert node1["software"]["rocm"] is None
        assert node2["provisioning"]["mac"] == "02:00:00:00:02:01"
        assert node2["bmc"]["host"] == PLACEHOLDER
        assert node2["hardware"]["gpus"][2] == {"index": 2, "vendor": "amd", "model": "Instinct MI300X",
                                                "pciBusId": "0000:46:00.0"}  # fmt: skip

    def test_switches_and_subnets(self, hosts):
        data = _draft(hosts).data
        assert data["switches"] == [
            {"name": "mgmt-sw-01", "type": "nvidia-cumulus", "ip": "198.51.100.2",
             "username": PLACEHOLDER, "password": PLACEHOLDER},
            {"name": "leaf-01", "type": "arista-eos", "ip": "198.51.100.3",
             "username": PLACEHOLDER, "password": PLACEHOLDER},
        ]  # fmt: skip
        assert data["subnets"] == [
            {"cidr": "192.0.2.0/24", "role": "backend"},
            {"cidr": "198.51.100.0/24", "role": "frontend"},
            {"cidr": "203.0.113.0/24", "role": "backend"},
        ]

    def test_notes_name_what_to_review(self, hosts):
        notes = _draft(hosts).notes
        assert "gpu-node-01/eno2: not listed, no rule matched; review it" in notes
        assert "gpu-node-01/ib0: not listed, it has no Ethernet MAC (infiniband link)" in notes
        assert "gpu-node-01/ens2f0np0: backend NIC has no IPv4 address; fill in its address" in notes
        assert any(note.startswith("gpu-node-02: 1 GPU(s) seen only on the PCI bus") for note in notes)

    def test_only_placeholders_stop_it_loading(self, hosts):
        draft = _draft(hosts)
        assert draft.problems == []
        assert "general.osImageUrl" in draft.placeholders
        config = parse_cluster_config(_fill(draft.data))
        assert [m.name for m in config.machines] == ["gpu-node-01", "gpu-node-02"]
        assert config.machine("gpu-node-02").hardware.gpus[0].vram_mib == 196592

    def test_dump(self, hosts):
        text = inventory.dump_inventory(_draft(hosts))
        assert text.startswith("# Cluster configuration written by `production-test discover`.")
        assert "#   - gpu-node-01/eno2: not listed" in text
        assert yaml.safe_load(text)["machines"][0]["name"] == "gpu-node-01"


EXISTING = """\
general:
  osImageUrl: http://192.0.2.1/os.img
  osUsername: ubuntu
  osPassword: !ENV ${TEST_OS_PASSWORD}
machines:
  - name: node-one
    bmc: {host: 192.0.2.121, username: admin, password: !ENV "${TEST_BMC_PASSWORD}"}
    provisioning: {mac: "02:00:00:00:01:01", ip: 198.51.100.21, gateway: 198.51.100.1, netmask: 255.255.255.0}
    hardware: {memoryGib: 2048}
    backendInterfaces:
      - {mac: "02:00:00:00:01:20", address: 203.0.113.121/24, name: data1}
  - name: offline
    bmc: {host: 192.0.2.130, username: admin, password: x}
    provisioning: {mac: "02:00:00:00:09:01", ip: 198.51.100.30, gateway: 198.51.100.1, netmask: 255.255.255.0}
switches:
  - {name: mgmt-sw-01, type: nvidia-cumulus, ip: 198.51.100.2, username: admin, password: !ENV "${TEST_SW_PASSWORD}"}
tenants:
  - {name: tenant-a, machines: [node-one]}
"""


class TestMerge:
    @pytest.fixture
    def existing(self, tmp_path):
        path = tmp_path / "cluster.yaml"
        path.write_text(EXISTING)
        return inventory.load_inventory_yaml(path)

    def test_existing_values_win(self, hosts, existing):
        data = _draft(hosts, existing).data
        node = data["machines"][0]
        assert node["name"] == "node-one"
        assert node["bmc"]["username"] == "admin"
        assert node["hardware"]["memoryGib"] == 2048
        assert node["hardware"]["cpu"]["sockets"] == 2
        assert data["tenants"] == [{"name": "tenant-a", "machines": ["node-one"]}]

    def test_interfaces_merge_by_mac(self, hosts, existing):
        backend = _draft(hosts, existing).data["machines"][0]["backendInterfaces"]
        assert [(b["mac"], b["address"], b.get("name"), b.get("rdmaDevice")) for b in backend] == [
            ("02:00:00:00:01:20", "203.0.113.121/24", "data1", "mlx5_1"),
            ("02:00:00:00:01:10", "203.0.113.21/24", None, "mlx5_0"),
        ]

    def test_uppercase_macs_match(self):
        existing = [{"mac": "02:00:00:00:AA:10", "address": "203.0.113.21/24"}]
        discovered = [{"mac": "02:00:00:00:aa:10", "address": "203.0.113.21/24", "rdmaDevice": "mlx5_0"}]
        notes = []
        merged = inventory._merge(existing, discovered, "backendInterfaces", notes)
        assert merged == [{"mac": "02:00:00:00:AA:10", "address": "203.0.113.21/24", "rdmaDevice": "mlx5_0"}]
        assert notes == []

    def test_missing_interface_is_noted(self):
        existing = [{"mac": "02:00:00:00:aa:10"}, {"mac": "02:00:00:00:aa:20"}]
        notes = []
        merged = inventory._merge(existing, [{"mac": "02:00:00:00:aa:10"}], "m.backendInterfaces", notes)
        assert merged == existing
        assert notes == ["m.backendInterfaces[02:00:00:00:aa:20]: in the inventory but not found; kept as written"]

    def test_changed_gpu_list_is_noted(self):
        existing = [{"index": i, "model": "H100"} for i in range(8)]
        notes = []
        assert inventory._merge(existing, existing[:7], "m.hardware.gpus", notes) == existing
        assert notes == ["m.hardware.gpus: kept the inventory's 8 item(s); discovery found a different 7"]

    def test_unreached_machines_are_kept(self, hosts, existing):
        draft = _draft(hosts, existing)
        assert [m["name"] for m in draft.data["machines"]] == ["node-one", "gpu-node-02", "offline"]
        assert "machines[offline]: in the inventory but not reached; kept as written" in draft.notes

    def test_conflicts_are_noted(self, hosts, existing):
        notes = _draft(hosts, existing).notes
        assert "machines[node-one].name: kept 'node-one' from the inventory; discovery found 'gpu-node-01'" in notes
        assert any(n.startswith("machines[node-one].hardware.memoryGib: kept 2048") for n in notes)

    def test_known_switch_is_not_added_again(self, hosts, existing):
        names = [s["name"] for s in _draft(hosts, existing).data["switches"]]
        assert names == ["mgmt-sw-01", "leaf-01"]

    def test_env_tags_survive(self, hosts, existing, monkeypatch, tmp_path):
        draft = _draft(hosts, existing)
        text = inventory.dump_inventory(draft)
        assert "osPassword: !ENV '${TEST_OS_PASSWORD}'" in text
        assert "password: !ENV '${TEST_BMC_PASSWORD}'" in text
        monkeypatch.setenv("TEST_SW_PASSWORD", "from-env")
        assert inventory.resolve_env(existing["switches"])[0]["password"] == "from-env"

        monkeypatch.setenv("TEST_OS_PASSWORD", "os-secret")
        monkeypatch.setenv("TEST_BMC_PASSWORD", "bmc-secret")
        path = tmp_path / "filled.yaml"
        path.write_text(inventory.dump_inventory(inventory.InventoryDraft(_fill(draft.data))))
        config = load_cluster_config(path)
        assert config.general.os_password == "os-secret"
        assert config.machine("node-one").bmc.password == "bmc-secret"

    def test_placeholder_in_existing_is_filled(self, hosts, existing):
        existing["machines"][0]["bmc"]["host"] = PLACEHOLDER
        assert _draft(hosts, existing).data["machines"][0]["bmc"]["host"] == "192.0.2.121"

    def test_bad_inventory_file(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("- a list\n")
        with pytest.raises(inventory.ClusterConfigError, match="mapping"):
            inventory.load_inventory_yaml(path)

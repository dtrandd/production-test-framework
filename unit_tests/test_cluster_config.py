# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the cluster configuration file format."""

import copy
from pathlib import Path
from typing import Any

import pytest

from production_test_framework.cluster_config import (
    PLACEHOLDER,
    ClusterConfigError,
    SwitchType,
    load_cluster_config,
    parse_cluster_config,
)
from production_test_framework.switch.switch_status import NVIDIA_SWITCH_TYPE

_BASE: dict[str, Any] = {
    "general": {"osImageUrl": "http://192.0.2.1/os.img", "osUsername": "ubuntu", "osPassword": "secret"},
    "machines": [
        {
            "name": "alpha",
            "bmc": {
                "host": "198.51.100.10",
                "username": "admin",
                "password": "bmcpass",
                "port": 443,
                "insecureTLS": True,
                "authType": "inline",
            },
            "provisioning": {
                "hostname": "alpha",
                "mac": "AA:BB:CC:DD:EE:01",
                "ip": "198.51.100.110",
                "gateway": "198.51.100.1",
                "netmask": "255.255.255.0",
                "installDisk": "/dev/nvme0n1",
                "nameServers": ["192.0.2.53"],
                "uefi": True,
            },
            "backendInterfaces": [{"mac": "AA:BB:CC:DD:EF:01", "address": "203.0.113.1/24", "name": "data0"}],
        },
        {
            "name": "beta",
            "bmc": {"host": "198.51.100.11", "username": "admin", "password": "bmcpass"},
            "provisioning": {
                "mac": "aa:bb:cc:dd:ee:02",
                "ip": "198.51.100.111",
                "gateway": "198.51.100.1",
                "netmask": "255.255.255.0",
            },
        },
    ],
    "switches": [
        {"name": "tor-1", "type": "nvidia-cumulus", "ip": "198.51.100.2", "username": "admin", "password": "swpass"}
    ],
    "tenants": [{"name": "tenant-a", "machines": ["alpha"]}, {"name": "tenant-b", "machines": ["beta"]}],
}

_DISCOVERED = {
    "hardware": {
        "cpu": {
            "vendor": "AuthenticAMD",
            "model": "AMD EPYC 9654 96-Core Processor",
            "sockets": 2,
            "coresPerSocket": 96,
            "threads": 384,
            "maxMhz": 3707.8,
        },
        "memoryGib": 1511.5,
        "gpus": [
            {"index": 0, "vendor": "nvidia", "model": "NVIDIA H100 80GB HBM3", "vramMib": 81559,
             "pciBusId": "00000000:18:00.0"},
            {"index": 1, "vendor": "amd", "model": "AMD Instinct MI300X", "vramMib": 196592,
             "pciBusId": "0000:1B:00.0"},
        ],
    },
    "software": {"os": "Ubuntu 22.04.4 LTS", "kernel": "5.15.0-105-generic", "cuda": "12.4", "rocm": None},
    "frontendInterfaces": [
        {"mac": "aa:bb:cc:dd:ee:01", "interface": "eno1", "address": "198.51.100.110/24", "speedMbps": 25000,
         "switch": {"name": "mgmt-1", "port": "swp1"}},
    ],
}  # fmt: skip


def _raw() -> dict[str, Any]:
    return copy.deepcopy(_BASE)


def _expect_error(raw: Any, fragment: str) -> str:
    with pytest.raises(ClusterConfigError) as exc:
        parse_cluster_config(raw)
    assert fragment in str(exc.value)
    return str(exc.value)


class TestParse:
    def test_full_file(self):
        config = parse_cluster_config(_raw())
        assert config.general.os_image_url == "http://192.0.2.1/os.img"
        assert (len(config.machines), len(config.switches), len(config.tenants)) == (2, 1, 2)
        alpha = config.machine("alpha")
        assert alpha.provisioning.hostname == "alpha"
        assert alpha.provisioning.install_disk == "/dev/nvme0n1"
        assert alpha.provisioning.name_servers == ("192.0.2.53",)
        assert alpha.provisioning.uefi is True
        assert (alpha.bmc.port, alpha.bmc.insecure_tls, alpha.bmc.auth_type) == (443, True, "inline")
        assert alpha.general == config.general

    def test_macs_are_lowercased(self):
        alpha = parse_cluster_config(_raw()).machine("alpha")
        assert alpha.macs == ("aa:bb:cc:dd:ee:01", "aa:bb:cc:dd:ef:01")

    def test_tenants_hold_the_same_machine_objects(self):
        config = parse_cluster_config(_raw())
        assert config.tenant("tenant-a").machines[0] is config.machine("alpha")

    def test_lookups(self):
        config = parse_cluster_config(_raw())
        assert config.tenant_of("beta").name == "tenant-b"
        assert config.switch("tor-1").type is SwitchType.NVIDIA_CUMULUS
        with pytest.raises(KeyError):
            config.machine("gamma")

    def test_machine_in_no_tenant(self):
        raw = _raw()
        raw["tenants"] = [{"name": "tenant-a", "machines": ["alpha"]}]
        assert parse_cluster_config(raw).tenant_of("beta") is None

    def test_optional_sections_may_be_absent(self):
        raw = _raw()
        del raw["switches"], raw["tenants"]
        raw["machines"][0].pop("backendInterfaces")
        raw["machines"][0]["provisioning"].pop("hostname")
        config = parse_cluster_config(raw)
        alpha = config.machine("alpha")
        assert (config.switches, config.tenants, config.playbooks, config.subnets) == ((), (), (), ())
        assert (alpha.backend_interfaces, alpha.frontend_interfaces) == ((), ())
        assert (alpha.hardware, alpha.software, alpha.provisioning.hostname) == (None, None, None)

    def test_playbooks_keep_file_order(self):
        raw = _raw()
        raw["playbooks"] = ["lldpd.yml", "drivers.yaml"]
        assert parse_cluster_config(raw).playbooks == ("lldpd.yml", "drivers.yaml")


class TestSwitches:
    def test_every_switch_status_driver_is_a_switch_type(self):
        assert NVIDIA_SWITCH_TYPE in {t.value for t in SwitchType}
        assert {"arista-eos", "cisco-nxos"} <= {t.value for t in SwitchType}

    def test_unsupported_type_lists_supported_values(self):
        raw = _raw()
        raw["switches"][0]["type"] = "acme-9000"
        message = _expect_error(raw, "switches[0].type")
        assert "nvidia-cumulus" in message

    def test_bad_ip(self):
        raw = _raw()
        raw["switches"][0]["ip"] = "not-an-ip"
        _expect_error(raw, "switches[0].ip")


class TestDiscoveredFields:
    def test_round_trip(self):
        raw = _raw()
        raw["machines"][0].update(copy.deepcopy(_DISCOVERED))
        raw["subnets"] = [{"cidr": "198.51.100.0/24", "role": "frontend"}, {"cidr": "203.0.113.0/24"}]
        config = parse_cluster_config(raw)
        alpha = config.machine("alpha")
        assert alpha.hardware.cpu.cores_per_socket == 96
        assert alpha.hardware.memory_gib == 1511.5
        assert [g.vendor for g in alpha.hardware.gpus] == ["nvidia", "amd"]
        assert alpha.hardware.gpus[1].pci_bus_id == "0000:1b:00.0"
        assert (alpha.software.cuda, alpha.software.rocm, alpha.software.nccl) == ("12.4", None, None)
        assert alpha.frontend_interfaces[0].switch.port == "swp1"
        assert [s.role for s in config.subnets] == ["frontend", "other"]

    def test_dump_round_trips_through_aliases(self):
        raw = _raw()
        raw["machines"][0].update(copy.deepcopy(_DISCOVERED))
        alpha = parse_cluster_config(raw).machine("alpha")
        dumped = alpha.model_dump(by_alias=True, exclude_none=True, exclude={"general"})
        assert dumped["hardware"]["cpu"]["coresPerSocket"] == 96
        assert dumped["bmc"]["insecureTLS"] is True

    def test_provisioning_nic_may_repeat_as_frontend_interface(self):
        raw = _raw()
        raw["machines"][0].update(copy.deepcopy(_DISCOVERED))
        assert parse_cluster_config(raw).machine("alpha").macs.count("aa:bb:cc:dd:ee:01") == 1

    def test_frontend_mac_shared_with_another_machine(self):
        raw = _raw()
        raw["machines"][1]["frontendInterfaces"] = [{"mac": "aa:bb:cc:dd:ee:01"}]
        _expect_error(raw, "duplicate MAC address")

    @pytest.mark.parametrize(
        ("path", "value", "fragment"),
        [
            (("hardware", "gpus"), [{"index": 0, "vendor": "intel", "model": "x"}], "hardware.gpus[0].vendor"),
            (("hardware", "gpus"), [{"index": 0, "vendor": "amd", "model": "x", "pciBusId": "18:00"}], "pciBusId"),
            (("hardware", "memoryGib"), -1, "hardware.memoryGib"),
            (("software", "cuda"), PLACEHOLDER, "software.cuda"),
            (("software", "unknownTool"), "1.0", "software.unknownTool"),
        ],
    )
    def test_bad_values(self, path, value, fragment):
        raw = _raw()
        raw["machines"][0].update(copy.deepcopy(_DISCOVERED))
        raw["machines"][0][path[0]][path[1]] = value
        _expect_error(raw, f"machines[0].{fragment}" if "." in fragment else fragment)

    @pytest.mark.parametrize(
        "subnets", [[{"cidr": "198.51.100.1/24"}], [{"cidr": "x"}], [{"cidr": "192.0.2.0/24", "role": "dmz"}]]
    )
    def test_bad_subnet(self, subnets):
        raw = _raw()
        raw["subnets"] = subnets
        _expect_error(raw, "subnets[0]")

    def test_duplicate_subnet(self):
        raw = _raw()
        raw["subnets"] = [{"cidr": "192.0.2.0/24"}, {"cidr": "192.0.2.0/24", "role": "backend"}]
        _expect_error(raw, "duplicate subnet")


class TestBackendInterfaces:
    def test_round_trip(self):
        backend = parse_cluster_config(_raw()).machine("alpha").backend_interfaces[0]
        assert (backend.mac, backend.address, backend.name) == ("aa:bb:cc:dd:ef:01", "203.0.113.1/24", "data0")

    @pytest.mark.parametrize("address", ["203.0.113.1", "203.0.113.300/24"])
    def test_bad_address(self, address):
        raw = _raw()
        raw["machines"][0]["backendInterfaces"][0]["address"] = address
        _expect_error(raw, "machines[0].backendInterfaces[0].address")

    def test_address_is_required(self):
        raw = _raw()
        del raw["machines"][0]["backendInterfaces"][0]["address"]
        _expect_error(raw, "machines[0].backendInterfaces[0].address")

    def test_duplicate_address(self):
        raw = _raw()
        raw["machines"][1]["backendInterfaces"] = [{"mac": "aa:bb:cc:dd:ef:02", "address": "203.0.113.1/24"}]
        _expect_error(raw, "duplicate backend address")


class TestRejected:
    @pytest.mark.parametrize(
        ("mutate", "fragment"),
        [
            (lambda r: r["general"].pop("osImageUrl"), "general.osImageUrl"),
            (lambda r: r.pop("general"), "general"),
            (lambda r: r["machines"][0]["provisioning"].pop("ip"), "machines[0].provisioning.ip"),
            (
                lambda r: r["machines"][0]["provisioning"].update(nameServers=["192.0.2.53", "192.0.2"]),
                "machines[0].provisioning.nameServers[1]",
            ),
            (lambda r: r["machines"][0]["bmc"].update(username="   "), "machines[0].bmc.username"),
            (lambda r: r["machines"][0]["bmc"].update(username=PLACEHOLDER), PLACEHOLDER),
            (lambda r: r["machines"][0]["provisioning"].update(mac="not-a-mac"), "machines[0].provisioning.mac"),
            (
                lambda r: r["machines"][0]["backendInterfaces"][0].update(mac="not-a-mac"),
                "machines[0].backendInterfaces[0].mac",
            ),
            (lambda r: r["machines"][0]["provisioning"].update(ip="198.51.100.999"), "machines[0].provisioning.ip"),
            (
                lambda r: r["machines"][0]["provisioning"].update(netmask="255.0.255.0"),
                "machines[0].provisioning.netmask",
            ),
            (lambda r: r["machines"][0]["provisioning"].update(netmsk="x"), "machines[0].provisioning.netmsk"),
            (lambda r: r.update(extra=1), "extra"),
            (lambda r: r["machines"][1].update(name="alpha"), "duplicate machine name"),
            (
                lambda r: r["machines"][1].update(
                    backendInterfaces=[{"mac": "aa:bb:cc:dd:ee:01", "address": "203.0.113.9/24"}]
                ),
                "duplicate MAC address",
            ),
            (lambda r: r["switches"].append(dict(r["switches"][0], ip="198.51.100.3")), "duplicate switch name"),
            (lambda r: r["tenants"].append({"name": "tenant-a", "machines": ["beta"]}), "duplicate tenant name"),
            (lambda r: r["tenants"].append({"name": "tenant-c", "machines": []}), "tenants[2].machines"),
            (lambda r: r["tenants"].append({"name": "tenant-c", "machines": ["gamma"]}), "no machine named 'gamma'"),
            (lambda r: r["tenants"].append({"name": "tenant-c", "machines": ["alpha"]}), "already belongs to tenant"),
            (lambda r: r.update(machines=[]), "at least one machine"),
            (lambda r: r.update(machines="alpha"), "machines"),
            (lambda r: r.update(playbooks=["dir/lldpd.yml"]), "playbooks[0]"),
            (lambda r: r.update(playbooks=["lldpd"]), "playbooks[0]"),
            (lambda r: r.update(playbooks=["lldpd.yml", "lldpd.yml"]), "duplicate playbook name"),
        ],
    )  # fmt: skip
    def test_invalid(self, mutate, fragment):
        raw = _raw()
        mutate(raw)
        _expect_error(raw, fragment)

    def test_non_mapping(self):
        _expect_error(["not", "a", "mapping"], "configuration file")


_FILE = """\
general:
  osImageUrl: "http://192.0.2.1/os.img"
  osUsername: ubuntu
  osPassword: !ENV ${TEST_OS_PASSWORD}
machines:
  - name: alpha
    bmc: {host: "198.51.100.10", username: admin, password: bmcpass}
    provisioning: {mac: "aa:bb:cc:dd:ee:01", ip: "198.51.100.110", gateway: "198.51.100.1", netmask: "255.255.255.0"}
"""


class TestLoad:
    def test_round_trip_resolves_env_tags(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("TEST_OS_PASSWORD", "from-env")
        path = tmp_path / "cluster.yaml"
        path.write_text(_FILE)
        config = load_cluster_config(path)
        assert config.general.os_password == "from-env"
        assert config.machine("alpha").provisioning.ip == "198.51.100.110"

    def test_unset_env_tag_is_blank(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("TEST_OS_PASSWORD", raising=False)
        path = tmp_path / "cluster.yaml"
        path.write_text(_FILE)
        with pytest.raises(ClusterConfigError, match="general.osPassword"):
            load_cluster_config(path)

    @pytest.mark.parametrize(("text", "fragment"), [("general: [unclosed", "invalid YAML"), ("", "empty")])
    def test_bad_file(self, tmp_path: Path, text, fragment):
        path = tmp_path / "cluster.yaml"
        path.write_text(text)
        with pytest.raises(ClusterConfigError, match=fragment):
            load_cluster_config(path)

    def test_missing_file(self, tmp_path: Path):
        with pytest.raises(ClusterConfigError, match="not found"):
            load_cluster_config(tmp_path / "absent.yaml")

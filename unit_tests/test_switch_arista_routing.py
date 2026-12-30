# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

from unittest.mock import MagicMock

import pytest

from production_test_framework.switch.arista.arista_eos_switch import AristaEosSwitch
from production_test_framework.switch.exceptions import SwitchAPIError
from production_test_framework.switch.models import NetworkSwitchConfig

_IPV6_SVI = "interface Vlan100\n   ipv6 address fd00::1/64\n"


def _switch(running_config: str = "") -> AristaEosSwitch:
    switch = AristaEosSwitch(NetworkSwitchConfig(host="h", username="u", password="p", verify_tls=False))
    switch._node = MagicMock()
    switch._node.run_commands.return_value = [{"output": running_config}]
    return switch


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("ipv6 unicast-routing\n", True),
        ("", False),
        ("ipv6 unicast-routing vrf blue\n", False),
    ],
)
def test_ipv6_routing_reads_running_config(config: str, expected: bool) -> None:
    switch = _switch(config)
    assert switch.ipv6_routing() is expected
    switch._node.run_commands.assert_called_once_with(
        ["show running-config section ^ipv6 unicast-routing"], encoding="text"
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_IPV6_SVI + "   no ipv6 nd ra disabled\n   ipv6 nd ra lifetime 1800\n", 1800),
        (_IPV6_SVI + "   ipv6 nd ra interval msec 200000\n   ipv6 nd ra lifetime 600\n", 600),
        (_IPV6_SVI + "   no ipv6 nd ra disabled\n   ipv6 nd ra lifetime 0\n", 0),
        (_IPV6_SVI, 1800),
        (_IPV6_SVI + "   ipv6 nd ra disabled\n   ipv6 nd ra lifetime 1800\n", None),
        (_IPV6_SVI + "   ipv6 nd ra disabled all\n   ipv6 nd ra lifetime 1800\n", None),
        ("interface Vlan100\n   ip address 10.0.0.1/24\n   ipv6 nd ra lifetime 1800\n", None),
        ("", None),
    ],
)
def test_router_advertisement_reads_running_config_with_defaults(config: str, expected: int | None) -> None:
    switch = _switch(config)
    assert switch.router_advertisement("100") == expected
    switch._node.run_commands.assert_called_once_with(["show running-config all interfaces Vlan100"], encoding="text")


def test_router_advertisement_rejects_an_unreadable_lifetime() -> None:
    with pytest.raises(SwitchAPIError, match="router lifetime"):
        _switch(_IPV6_SVI + "   ipv6 nd ra lifetime soon\n").router_advertisement("100")

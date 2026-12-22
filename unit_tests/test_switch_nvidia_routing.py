# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

from unittest.mock import MagicMock

import pytest

from production_test_framework.switch.exceptions import SwitchAPIError
from production_test_framework.switch.models import NetworkSwitchConfig
from production_test_framework.switch.nvidia.nvidia_cumulus_switch import NvidiaCumulusSwitch

_ADDRESS = {"fd00::1/64": {}}


def _switch(get: dict | SwitchAPIError | None = None) -> NvidiaCumulusSwitch:
    switch = NvidiaCumulusSwitch(
        NetworkSwitchConfig(host="10.0.0.1", username="admin", password="secret", verify_tls=False, port=8765)
    )
    switch._run_api_call = MagicMock(  # type: ignore[method-assign]
        side_effect=get if isinstance(get, Exception) else None, return_value=get or {}
    )
    return switch


def _svi(key: str, ra: dict | None = None, address: dict | None = None) -> dict:
    family: dict = {"address": _ADDRESS if address is None else address}
    if ra is not None:
        family["neighbor-discovery"] = {"router-advertisement": ra}
    return {"type": "svi", key: family}


def test_ipv6_routing_is_always_on() -> None:
    switch = _switch()
    assert switch.ipv6_routing() is True
    switch._run_api_call.assert_not_called()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_svi("ip", {"enable": "on", "lifetime": 600}), 600),
        (_svi("ip", {"enable": "on"}), 1800),
        (_svi("ip", {"enable": "off", "lifetime": 600}), None),
        (_svi("ipv6", {"state": "enabled", "lifetime": 900}), 900),
        (_svi("ipv6", {"state": "disabled", "lifetime": 900}), None),
        (_svi("ip"), None),
        (_svi("ip", {"enable": "on", "lifetime": 600}, address={"10.0.0.1/24": {}}), None),
        (_svi("ip", {"enable": "on", "lifetime": 600}, address={"10.0.0.1/24": {}, "fe80::1/64": {}}), None),
        ({"type": "svi"}, None),
    ],
)
def test_router_advertisement_reads_applied_svi(body: dict, expected: int | None) -> None:
    switch = _switch(body)
    assert switch.router_advertisement("100") == expected
    switch._run_api_call.assert_called_once_with("/interface/vlan100", params={"rev": "applied"})


def test_router_advertisement_with_the_address_in_the_other_container() -> None:
    body = {"type": "svi", "ipv6": {"address": _ADDRESS}, "ip": {"neighbor-discovery": {}}}
    body["ipv6"]["neighbor-discovery"] = {"router-advertisement": {"state": "enabled", "lifetime": 1200}}
    assert _switch(body).router_advertisement("100") == 1200


def test_router_advertisement_without_svi_is_none() -> None:
    assert _switch(SwitchAPIError("API call failed: 404 not found", 404)).router_advertisement("100") is None


@pytest.mark.parametrize(("key", "off"), [("ip", {"enable": "off"}), ("ipv6", {"state": "disabled"})])
def test_router_advertisement_with_neighbor_discovery_off_is_none(key: str, off: dict) -> None:
    body = _svi(key, {"enable": "on", "state": "enabled", "lifetime": 600})
    body[key]["neighbor-discovery"].update(off)
    assert _switch(body).router_advertisement("100") is None


@pytest.mark.parametrize("lifetime", ["soon", "1800", True])
def test_router_advertisement_rejects_an_unreadable_lifetime(lifetime: object) -> None:
    with pytest.raises(SwitchAPIError, match="router lifetime"):
        _switch(_svi("ip", {"enable": "on", "lifetime": lifetime})).router_advertisement("100")

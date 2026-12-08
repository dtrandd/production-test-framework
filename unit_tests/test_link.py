# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for measuring the network link to a remote host."""

from unittest.mock import patch

import pytest

from production_test_framework.host import Host
from production_test_framework.link import LinkLimits, LinkQuality, link_problem, measure_link
from production_test_framework.ssh import CommandResult

GOOD_PING = """PING gpu-node (192.0.2.7) 56(84) bytes of data.

--- gpu-node ping statistics ---
20 packets transmitted, 20 received, 0% packet loss, time 3805ms
rtt min/avg/max/mdev = 21.997/22.778/24.999/1.119 ms
"""

BAD_PING = """PING gpu-node (192.0.2.7) 56(84) bytes of data.

--- gpu-node ping statistics ---
20 packets transmitted, 8 received, 60% packet loss, time 4067ms
rtt min/avg/max/mdev = 485.810/552.908/620.006/67.098 ms
"""

BLOCKED_PING = """PING gpu-node (192.0.2.7) 56(84) bytes of data.

--- gpu-node ping statistics ---
20 packets transmitted, 0 received, 100% packet loss, time 3999ms
"""


def _patched(ping: CommandResult, ssh: CommandResult, ssh_seconds: float = 0.5):
    clock = iter([100.0, 100.0 + ssh_seconds])
    return (
        patch("production_test_framework.link.run_command", side_effect=[ping, ssh]),
        patch("production_test_framework.link.time.monotonic", side_effect=lambda: next(clock)),
    )


def _measure(ping_text: str, ssh: CommandResult | None = None, ssh_seconds: float = 0.5):
    run, clock = _patched(
        CommandResult(1 if "60%" in ping_text else 0, ping_text, ""),
        CommandResult(0, "", "") if ssh is None else ssh,
        ssh_seconds,
    )
    with run as calls, clock:
        quality = measure_link(Host("alice@gpu-node"))
    return quality, calls


class TestMeasureLink:
    def test_reads_ping_statistics_and_times_ssh(self):
        quality, calls = _measure(GOOD_PING, ssh_seconds=0.5)
        assert quality == LinkQuality("alice@gpu-node", 20, 20, 22.778, 24.999, 0.5, "")
        assert calls.call_args_list[0].args[0][-1] == "gpu-node"
        assert "ControlPath=none" in calls.call_args_list[1].args[0]

    def test_a_lossy_link_is_over_every_limit(self):
        quality, _ = _measure(BAD_PING, ssh_seconds=46.5)
        assert quality.loss_pct == 60
        assert quality.problems(LinkLimits()) == [
            "60% of 20 pings lost (limit 5%)",
            "553 ms average round trip (limit 200 ms)",
            "a fresh ssh command took 46.5 s (limit 10 s)",
        ]

    def test_blocked_icmp_with_working_ssh_is_not_a_problem(self):
        quality, _ = _measure(BLOCKED_PING)
        assert quality.problems(LinkLimits()) == []

    def test_failed_ssh_is_a_problem(self):
        quality, _ = _measure(
            BLOCKED_PING, CommandResult(255, "", "ssh: connect to host gpu-node port 22: Connection timed out")
        )
        assert quality.problems(LinkLimits()) == [
            "100% of 20 pings lost (limit 5%)",
            "ssh failed: ssh: connect to host gpu-node port 22: Connection timed out",
        ]


class TestLinkLimits:
    def test_defaults(self):
        assert LinkLimits.from_environment({}) == LinkLimits(5.0, 200.0, 10.0)

    def test_reads_each_variable(self):
        environ = {"LINK_MAX_LOSS_PCT": "2", "LINK_MAX_RTT_MS": " 100 ", "LINK_MAX_SSH_SECONDS": ""}
        assert LinkLimits.from_environment(environ) == LinkLimits(2.0, 100.0, 10.0)

    @pytest.mark.parametrize("value", ["-1", "lots", "nan"])
    def test_refuses_a_bad_value(self, value):
        with pytest.raises(ValueError, match="LINK_MAX_RTT_MS"):
            LinkLimits.from_environment({"LINK_MAX_RTT_MS": value})


class TestLinkProblem:
    def test_a_local_host_is_not_measured(self):
        with patch("production_test_framework.link.measure_link") as measure:
            assert link_problem(Host("localhost")) is None
        measure.assert_not_called()

    def test_names_the_host_the_problems_and_the_way_out(self):
        bad = LinkQuality("alice@gpu-node", 20, 8, 552.9, 620.0, 46.5, "")
        with patch("production_test_framework.link.measure_link", return_value=bad):
            problem = link_problem(Host("alice@gpu-node"), LinkLimits())
        assert problem.startswith("the network link from this machine to alice@gpu-node is unstable: 60% of 20")
        assert "Run the test on the target itself" in problem and "LINK_MAX_LOSS_PCT" in problem

    def test_a_good_link_is_fine(self):
        good = LinkQuality("alice@gpu-node", 20, 20, 22.8, 25.0, 0.4, "")
        with patch("production_test_framework.link.measure_link", return_value=good):
            assert link_problem(Host("alice@gpu-node"), LinkLimits()) is None

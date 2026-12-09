# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for the production test's settings, runner, status display and command line."""

import io
import json
import logging
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from production_test_framework.host import PasswordHost
from production_test_framework.production_test import cli, log, settings, status
from production_test_framework.production_test.discovery import probe
from production_test_framework.production_test.runner import RunContext, Runner, State, StatusEvent
from production_test_framework.ssh import CommandResult
from production_test_framework.switch.models import NetworkSwitchStatus, Port

FIXTURES = Path(__file__).parent / "fixtures" / "discovery"


@pytest.fixture(autouse=True)
def _restore_logging():
    logger = logging.getLogger(log.LOGGER_NAME)
    handlers, propagate, level = list(logger.handlers), logger.propagate, logger.level
    yield
    for handler in [h for h in logger.handlers if h not in handlers]:
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = propagate
    logger.setLevel(level)


class TestSettings:
    def test_defaults(self):
        loaded = settings.load_settings()
        assert loaded.stages == ["discover"]
        assert loaded.output.dir == settings.DEFAULT_OUTPUT_DIR
        assert loaded.log_file == settings.DEFAULT_OUTPUT_DIR / "production-test.log"

    def test_file_then_overrides(self, tmp_path):
        path = tmp_path / "run.yaml"
        path.write_text("seeds:\n  hosts: [a, b]\nssh:\n  user: ops\n  concurrency: 4\n")
        loaded = settings.load_settings(
            path, [("ssh.user", "admin"), settings.parse_override("discovery.backendCidrs=[203.0.113.0/24]")]
        )
        assert (loaded.seeds.hosts, loaded.ssh.user, loaded.ssh.concurrency) == (["a", "b"], "admin", 4)
        assert loaded.discovery.backend_cidrs == ["203.0.113.0/24"]

    @pytest.mark.parametrize(
        ("text", "key", "value"),
        [("ssh.concurrency=8", "ssh.concurrency", 8), ("a.b=", "a.b", ""), ("x=[1, 2]", "x", [1, 2])],
    )
    def test_parse_override(self, text, key, value):
        assert settings.parse_override(text) == (key, value)

    @pytest.mark.parametrize("text", ["no-equals", "=value"])
    def test_bad_override(self, text):
        with pytest.raises(settings.SettingsError):
            settings.parse_override(text)

    @pytest.mark.parametrize(
        ("overrides", "fragment"),
        [
            ([("ssh.concurrency", 0)], "ssh.concurrency"),
            ([("seeds.cidrs", ["not-a-network"])], r"seeds\.cidrs\[0\]"),
            ([("seeds.cidrs", ["2001:db8::/120"])], r"seeds\.cidrs\[0\]"),
            ([("unknown", 1)], "unknown"),
            ([("discovery.query_switches", True)], r"discovery\.query_switches: Extra inputs"),
            ([("ssh", 1), ("ssh.user", "x")], "ssh is not a section"),
        ],
    )
    def test_invalid(self, overrides, fragment):
        with pytest.raises(settings.SettingsError, match=fragment):
            settings.load_settings(None, overrides)

    def test_missing_file(self, tmp_path):
        with pytest.raises(settings.SettingsError, match="not found"):
            settings.load_settings(tmp_path / "absent.yaml")

    def test_example_config_loads(self):
        example = Path(__file__).parents[1] / "examples" / "production-test.yaml"
        assert settings.load_settings(example).seeds.cidrs


class _Stage:
    def __init__(self, name, outcome=State.DONE, error=None):
        self.name, self.outcome, self.error, self.ran = name, outcome, error, False

    def run(self, ctx, emit):
        self.ran = True
        if self.error:
            raise self.error
        emit(StatusEvent(self.name, "host-a", State.DONE))
        return self.outcome

    def summary(self, ctx):
        return None


class TestRunner:
    def test_runs_stages_in_order(self):
        events = []
        stages = [_Stage("one"), _Stage("two", State.WARN)]
        outcomes = Runner(stages, events.append).run(RunContext(settings.RunSettings()))
        assert outcomes == {"one": State.DONE, "two": State.WARN}
        assert [(e.stage, e.target, e.state) for e in events if e.target == ""] == [
            ("one", "", State.PENDING),
            ("two", "", State.PENDING),
            ("one", "", State.RUNNING),
            ("one", "", State.DONE),
            ("two", "", State.RUNNING),
            ("two", "", State.WARN),
        ]

    def test_a_failure_skips_the_rest(self):
        events = []
        later = _Stage("two")
        outcomes = Runner([_Stage("one", error=RuntimeError("boom")), later], events.append).run(
            RunContext(settings.RunSettings())
        )
        assert outcomes == {"one": State.FAIL, "two": State.SKIPPED}
        assert not later.ran
        assert StatusEvent("one", "", State.FAIL, "RuntimeError: boom") in events


class TestStatus:
    def test_board_tracks_elapsed_time(self):
        clock = iter([0.0, 1.0, 3.5, 4.0])
        board = status.StatusBoard(clock=lambda: next(clock))
        board.update(StatusEvent("discover", "a", State.RUNNING, "probing"))
        board.update(StatusEvent("discover", "a", State.DONE))
        (row,) = board.rows()
        assert (row.state, row.detail, row.elapsed(10.0)) == (State.DONE, "", "1.0s")

    def test_a_retried_row_times_the_retry(self):
        clock = iter([0.0, 1.0, 30.0, 32.0])
        board = status.StatusBoard(clock=lambda: next(clock))
        for state in (State.RUNNING, State.FAIL, State.RUNNING, State.DONE):
            board.update(StatusEvent("discover", "a", state))
        assert board.rows()[0].elapsed(40.0) == "2.0s"

    def test_plain_output_logs_each_event(self, caplog):
        console = Console(file=io.StringIO(), force_terminal=False)
        with caplog.at_level(logging.INFO), status.status_display(console, live=True) as (emit, _pause):
            emit(StatusEvent("discover", "a", State.WARN, "no driver"))
        assert "discover/a: warn (no driver)" in caplog.text

    def test_live_output_renders_the_table(self):
        out = io.StringIO()
        console = Console(file=out, force_terminal=True, width=120)
        with status.status_display(console, live=True) as (emit, _pause):
            emit(StatusEvent("discover", "198.51.100.21", State.DONE, "gpu-node-01"))
        assert "Test status" in out.getvalue()
        assert "198.51.100.21" in out.getvalue()

    def test_live_events_go_to_the_file_only(self, tmp_path):
        out = io.StringIO()
        console = Console(file=out, force_terminal=True, width=120)
        logger = log.setup_logging("INFO", tmp_path / "run.log", console)
        with status.status_display(console, live=True) as (emit, _pause):
            emit(StatusEvent("discover", "198.51.100.21", State.FAIL, "Permission denied"))
        for handler in logger.handlers:
            handler.flush()
        assert "discover/198.51.100.21: fail (Permission denied)" in (tmp_path / "run.log").read_text()
        assert "discover/198.51.100.21: fail" not in out.getvalue()

    def test_pause_clears_the_table(self):
        out = io.StringIO()
        console = Console(file=out, force_terminal=True, width=120)
        with status.status_display(console, live=True) as (emit, pause):
            emit(StatusEvent("discover", "198.51.100.21", State.FAIL, "Permission denied"))
            with pause():
                console.print("PROMPT")
        before_prompt = out.getvalue().split("PROMPT")[0]
        assert "\x1b[2K" in before_prompt.rsplit("Test status", 1)[-1]


class TestLogging:
    def test_console_and_file(self, tmp_path):
        out = io.StringIO()
        logger = log.setup_logging("WARNING", tmp_path / "run.log", Console(file=out, width=200))
        logging.getLogger("production_test_framework.x").info("detail only in the file")
        logging.getLogger("production_test_framework.x").warning("shown on the console")
        for handler in logger.handlers:
            handler.flush()
        assert "shown on the console" in out.getvalue()
        assert "detail only" not in out.getvalue()
        assert "detail only in the file" in (tmp_path / "run.log").read_text()

    def test_setup_twice_replaces_handlers(self, tmp_path):
        console = Console(file=io.StringIO())
        log.setup_logging("INFO", None, console)
        logger = log.setup_logging("INFO", None, console)
        assert len([h for h in logger.handlers if getattr(h, "_production_test", False)]) == 1


def _fake_probe(host, timeout=120):
    name = {"198.51.100.21": "nvidia", "198.51.100.22": "amd"}.get(host.hostname)
    if name is None:
        return {}, CommandResult(255, "", "ssh: connect to host port 22: No route to host")
    output = (FIXTURES / f"probe_{name}_host.txt").read_text()
    return probe.split_sections(output), CommandResult(0, output, "")


class TestCli:
    runner = CliRunner()

    def _discover(self, tmp_path, *args):
        with patch("production_test_framework.production_test.discovery.stage.probe_host", _fake_probe):
            return self.runner.invoke(
                cli.app, ["discover", "--no-live", "-o", str(tmp_path), *args], catch_exceptions=False
            )

    def test_discover_writes_the_inventory(self, tmp_path):
        result = self._discover(tmp_path, "-H", "198.51.100.21", "-H", "198.51.100.22", "-H", "198.51.100.99")
        assert result.exit_code == 0, result.output
        data = yaml.safe_load((tmp_path / "discovered-inventory.yaml").read_text())
        assert [m["name"] for m in data["machines"]] == ["gpu-node-01", "gpu-node-02"]
        assert (tmp_path / "discovery.json").is_file()
        assert "host:gpu-node-01" in (tmp_path / "topology.dot").read_text()
        assert result.output.splitlines()[1].strip(" │") == cli.BANNER
        assert "198.51.100.99" in result.output
        assert "No route to host" in (tmp_path / "production-test.log").read_text()

    def test_rerun_keeps_an_edited_inventory(self, tmp_path):
        self._discover(tmp_path, "-H", "198.51.100.21")
        inventory = tmp_path / "discovered-inventory.yaml"
        edited = inventory.read_text().replace("CHANGEME", "edited", 1)
        inventory.write_text(edited)
        self._discover(tmp_path, "-H", "198.51.100.21")
        assert (tmp_path / "discovered-inventory.yaml.bak").read_text() == edited
        assert "CHANGEME" in inventory.read_text()

    def test_unchanged_rerun_makes_no_backup(self, tmp_path):
        self._discover(tmp_path, "-H", "198.51.100.21")
        self._discover(tmp_path, "-H", "198.51.100.21")
        assert not (tmp_path / "discovered-inventory.yaml.bak").exists()

    def test_discover_prints_switches_and_topology(self, tmp_path, monkeypatch):
        monkeypatch.setenv("COLUMNS", "200")
        result = self._discover(tmp_path, "-H", "198.51.100.21", "-H", "198.51.100.22")
        lines = result.output.splitlines()
        switches = lines[next(i for i, line in enumerate(lines) if "Switches" in line) :]
        assert any("mgmt-sw-01" in s and "198.51.100.2 " in s and "lldp" in s and "frontend" in s for s in switches)
        topology = lines[next(i for i, line in enumerate(lines) if "Topology" in line) :]
        row = next(line for line in topology if "swp21" in line)
        assert "gpu-node-01" in row and "eno1" in row and "frontend" in row
        leaf = next(line for line in switches if "leaf-01" in line)
        assert "Arista Networks EOS version 4.32.1F" in leaf

    def test_unknown_switch_type_is_not_queried(self, tmp_path):
        inventory = tmp_path / "cluster.yaml"
        switch = {"name": "leaf1", "type": "arista", "ip": "192.0.2.2", "username": "u", "password": "p"}
        inventory.write_text(yaml.safe_dump({"switches": [switch]}))
        with patch("production_test_framework.production_test.discovery.stage.create_switch") as factory:
            result = self._discover(tmp_path, "-H", "198.51.100.21", "-i", str(inventory), "--query-switches")
        assert result.exit_code == 0, result.output
        factory.assert_not_called()
        text = (tmp_path / "discovered-inventory.yaml").read_text()
        assert "switch leaf1: not queried (type: Input should be 'nvidia-cumulus'" in text

    def test_links_that_are_down_are_reported(self, tmp_path, monkeypatch):
        monkeypatch.setenv("COLUMNS", "200")
        inventory = tmp_path / "cluster.yaml"
        switch = {"name": "mgmt-sw-01", "type": "nvidia-cumulus", "ip": "198.51.100.2", "username": "u"}
        switch["password"] = "p"
        inventory.write_text(yaml.safe_dump({"switches": [switch]}))
        status = NetworkSwitchStatus("1d", "mgmt-sw-01", "Spectrum", "MSN2201", "MT0001", "13.2010.1234", "5.9.1")
        fake = MagicMock(mac_table=[], ports=[Port("swp21", admin_up=True, oper_up=False)], status=status)
        with patch("production_test_framework.production_test.discovery.stage.create_switch", return_value=fake):
            result = self._discover(tmp_path, "-H", "198.51.100.21", "-i", str(inventory), "--query-switches")
        assert result.exit_code == 0, result.output
        text = (tmp_path / "discovered-inventory.yaml").read_text()
        assert "gpu-node-01/ens2f0np0: backend NIC link is down (no carrier)" in text
        assert "mgmt-sw-01/swp21: switch port to gpu-node-01/eno1 is down" in text
        assert text.count("is down") == 2
        raw = json.loads((tmp_path / "discovery.json").read_text())
        assert raw["switchPorts"]["mgmt-sw-01"]["swp21"]["oper_up"] is False
        assert raw["switches"]["mgmt-sw-01"]["status"]["software_version"] == "5.9.1"
        assert raw["switches"]["leaf-01"] == {
            "lldpDescription": "Arista Networks EOS version 4.32.1F running on an Arista DCS-7060X6",
            "status": None,
        }
        switch_row = next(line for line in result.output.splitlines() if "│ mgmt-sw-01" in line and "MSN2201" in line)
        assert "5.9.1 (firmware 13.2010.1234)" in switch_row
        row = next(line for line in result.output.splitlines() if "swp21" in line and "eno1" in line)
        assert "down" in row and "up" in row
        assert "ens2f0np0 link down (no carrier)" in result.output
        assert "discover: warn" in (tmp_path / "production-test.log").read_text()

    def test_one_host_failing_to_parse_keeps_the_others(self, tmp_path):
        def probe_or_raise(host, timeout=120):
            if host.hostname == "198.51.100.22":
                raise AttributeError("'str' object has no attribute 'get'")
            return _fake_probe(host, timeout)

        with patch("production_test_framework.production_test.discovery.stage.probe_host", probe_or_raise):
            result = self.runner.invoke(
                cli.app, ["discover", "--no-live", "-o", str(tmp_path), "-H", "198.51.100.21", "-H", "198.51.100.22"]
            )
        assert result.exit_code == 0, result.output
        data = yaml.safe_load((tmp_path / "discovered-inventory.yaml").read_text())
        assert [m["name"] for m in data["machines"]] == ["gpu-node-01"]
        assert (
            "198.51.100.22: not reached (probe failed: AttributeError"
            in (tmp_path / "discovered-inventory.yaml").read_text()
        )

    def test_discover_fails_when_nothing_answers(self, tmp_path):
        result = self._discover(tmp_path, "-H", "198.51.100.99")
        assert result.exit_code == cli.EXIT_FAILED

    def test_discover_needs_somewhere_to_start(self, tmp_path):
        result = self._discover(tmp_path)
        assert result.exit_code == cli.EXIT_USAGE
        assert "nothing to discover" in result.output

    def test_bad_setting_is_a_usage_error(self, tmp_path):
        result = self._discover(tmp_path, "-H", "x", "--set", "ssh.concurrency=0")
        assert result.exit_code == cli.EXIT_USAGE
        assert "ssh.concurrency" in result.output

    def test_run_rejects_unknown_stage(self, tmp_path):
        result = self.runner.invoke(cli.app, ["run", "--no-live", "-o", str(tmp_path), "-s", "burn-in"])
        assert result.exit_code == cli.EXIT_USAGE
        assert "unknown stage" in result.output

    def test_run_with_config(self, tmp_path):
        config = tmp_path / "run.yaml"
        config.write_text(f"seeds:\n  hosts: [198.51.100.21]\noutput:\n  dir: {tmp_path / 'out'}\n")
        with patch("production_test_framework.production_test.discovery.stage.probe_host", _fake_probe):
            result = self.runner.invoke(cli.app, ["run", "--no-live", "-c", str(config)], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert (tmp_path / "out" / "discovered-inventory.yaml").is_file()

    def test_validate(self, tmp_path):
        discovered = self._discover(tmp_path, "-H", "198.51.100.21")
        assert discovered.exit_code == 0
        result = self.runner.invoke(cli.app, ["inventory", "validate", str(tmp_path / "discovered-inventory.yaml")])
        assert result.exit_code == cli.EXIT_FAILED
        assert "CHANGEME" in result.output

        good = tmp_path / "good.yaml"
        good.write_text(
            "general: {osImageUrl: u, osUsername: u, osPassword: p}\n"
            "machines:\n"
            "  - name: a\n"
            "    bmc: {host: 192.0.2.1, username: u, password: p}\n"
            "    provisioning: {mac: '02:00:00:00:00:01', ip: 192.0.2.2, gateway: 192.0.2.1, netmask: 255.255.255.0}\n"
        )
        result = self.runner.invoke(cli.app, ["inventory", "validate", str(good)])
        assert result.exit_code == 0, result.output
        assert f"{good}: valid" in result.output.replace("\n", "")


_DENIED = CommandResult(255, "", "ops@host: Permission denied (publickey,password).")
_PASSWORDS = {"198.51.100.22": ("gpuadmin", "s3cret-a"), "198.51.100.23": ("other", "s3cret-b")}


def _node_three() -> str:
    output = (FIXTURES / "probe_amd_host.txt").read_text()
    return output.replace("gpu-node-02", "gpu-node-03").replace("02:00:00:00:02:", "02:00:00:00:03:")


def _mixed_probe(host, timeout=120):
    """198.51.100.21 takes a key; .22 and .23 refuse keys and take only their own password."""
    if not isinstance(host, PasswordHost):
        if host.hostname == "198.51.100.21":
            return _fake_probe(host)
        return {}, _DENIED
    executor = host._executor
    if _PASSWORDS.get(host.hostname) != (executor.username, executor.password):
        return {}, CommandResult(-1, "", f"Failed to connect to {host.hostname}: Authentication failed.")
    output = _node_three() if host.hostname == "198.51.100.23" else (FIXTURES / "probe_amd_host.txt").read_text()
    return probe.split_sections(output), CommandResult(0, output, "")


class TestAskPassword:
    runner = CliRunner()
    HOSTS = ["-H", "198.51.100.21", "-H", "198.51.100.22", "-H", "198.51.100.23"]

    def _discover(self, tmp_path, answers, *args, terminal=True):
        asked = []

        def fake_prompt(console, pause):
            def ask(hosts, default_user):
                asked.append((list(hosts), default_user))
                return answers.pop(0) if answers else None

            return ask

        with (
            patch("production_test_framework.production_test.discovery.stage.probe_host", _mixed_probe),
            patch.object(cli, "_can_prompt", return_value=terminal),
            patch.object(cli, "_terminal_prompt", fake_prompt),
        ):
            result = self.runner.invoke(
                cli.app, ["discover", "--no-live", "-o", str(tmp_path), "-u", "ops", *self.HOSTS, *args]
            )
        return result, asked

    def _machines(self, tmp_path):
        data = yaml.safe_load((tmp_path / "discovered-inventory.yaml").read_text())
        return [m["name"] for m in data["machines"]]

    def test_one_round_per_group_of_credentials(self, tmp_path):
        result, asked = self._discover(tmp_path, [("gpuadmin", "s3cret-a"), ("other", "s3cret-b")], "-k")
        assert result.exit_code == 0, result.output
        assert asked == [(["198.51.100.22", "198.51.100.23"], "ops"), (["198.51.100.23"], "gpuadmin")]
        assert self._machines(tmp_path) == ["gpu-node-01", "gpu-node-02", "gpu-node-03"]
        for text in (
            result.output,
            (tmp_path / "production-test.log").read_text(),
            (tmp_path / "discovery.json").read_text(),
            (tmp_path / "discovered-inventory.yaml").read_text(),
        ):
            assert "s3cret" not in text
        assert "password login as gpuadmin" in (tmp_path / "production-test.log").read_text()

    def test_empty_username_skips_the_rest(self, tmp_path):
        result, asked = self._discover(tmp_path, [("gpuadmin", "s3cret-a"), ("", "")], "-k")
        assert result.exit_code == 0, result.output
        assert len(asked) == 2
        assert self._machines(tmp_path) == ["gpu-node-01", "gpu-node-02"]
        assert "198.51.100.23: not reached" in (tmp_path / "discovered-inventory.yaml").read_text()

    def test_without_the_option_nothing_prompts(self, tmp_path):
        result, asked = self._discover(tmp_path, [("gpuadmin", "s3cret-a")])
        assert asked == []
        assert self._machines(tmp_path) == ["gpu-node-01"]
        assert "rerun with --ask-password" in (tmp_path / "production-test.log").read_text()

    def test_without_a_terminal_nothing_prompts(self, tmp_path):
        result, asked = self._discover(tmp_path, [("gpuadmin", "s3cret-a")], "-k", terminal=False)
        assert asked == []
        assert "rerun on a terminal (docker run -it)" in (tmp_path / "production-test.log").read_text()

    def test_config_key(self, tmp_path):
        config = tmp_path / "run.yaml"
        config.write_text("ssh:\n  askPassword: true\n")
        result, asked = self._discover(tmp_path, [("gpuadmin", "s3cret-a"), ("other", "s3cret-b")], "-c", str(config))
        assert result.exit_code == 0, result.output
        assert len(asked) == 2

    def test_terminal_prompt(self):
        console = Console(file=io.StringIO())
        with patch.object(cli.Prompt, "ask", side_effect=["gpuadmin", "s3cret"]) as ask:
            answer = cli._terminal_prompt(console, nullcontext)(["198.51.100.22"], "ops")
        assert answer == ("gpuadmin", "s3cret")
        assert ask.call_args_list[0].kwargs["default"] == "ops"
        assert ask.call_args_list[1].kwargs["password"] is True
        assert "198.51.100.22" in console.file.getvalue()

    def test_terminal_prompt_skip(self):
        with patch.object(cli.Prompt, "ask", side_effect=[""]):
            assert cli._terminal_prompt(Console(file=io.StringIO()), nullcontext)(["h"], None) is None

    @pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
    def test_terminal_prompt_interrupted_skips(self, interrupt):
        with patch.object(cli.Prompt, "ask", side_effect=["gpuadmin", interrupt]):
            assert cli._terminal_prompt(Console(file=io.StringIO()), nullcontext)(["h"], None) is None

    def test_interrupted_prompt_keeps_the_probed_hosts(self, tmp_path):
        with (
            patch("production_test_framework.production_test.discovery.stage.probe_host", _mixed_probe),
            patch.object(cli, "_can_prompt", return_value=True),
            patch.object(cli.Prompt, "ask", side_effect=EOFError),
        ):
            result = self.runner.invoke(cli.app, ["discover", "--no-live", "-o", str(tmp_path), "-k", *self.HOSTS])
        assert result.exit_code == 0, result.output
        assert self._machines(tmp_path) == ["gpu-node-01"]

    @pytest.mark.parametrize(("stdout", "stdin", "expected"), [(True, True, True), (True, False, False)])
    def test_can_prompt_needs_a_terminal_on_both_ends(self, stdout, stdin, expected):
        console = Console(file=io.StringIO(), force_terminal=stdout)
        with patch.object(cli.sys.stdin, "isatty", return_value=stdin):
            assert cli._can_prompt(console) is expected


class TestHostKeys:
    runner = CliRunner()

    def _run(self, tmp_path, stderr, *args):
        seen = []

        def probe_failing(host, timeout=120):
            seen.append(host.ssh_options)
            self.argv = host.argv(["true"])
            return {}, CommandResult(255, "", stderr)

        with patch("production_test_framework.production_test.discovery.stage.probe_host", probe_failing):
            self.runner.invoke(cli.app, ["discover", "--no-live", "-o", str(tmp_path), "-H", "root@gpu-node", *args])
        return seen, (tmp_path / "production-test.log").read_text()

    def test_unknown_keys_are_accepted_by_default(self, tmp_path):
        seen, _ = self._run(tmp_path, "Permission denied (publickey).")
        assert seen == [("StrictHostKeyChecking=accept-new",)]

    def test_probe_leaves_no_control_master(self, tmp_path):
        self._run(tmp_path, "Permission denied (publickey).")
        assert "ControlPath=none" in self.argv
        assert not any(arg.startswith("ControlMaster") for arg in self.argv)

    def test_configured_checking_is_kept(self, tmp_path):
        seen, log_text = self._run(
            tmp_path, "Host key verification failed.", "--set", "ssh.options=[StrictHostKeyChecking=yes]"
        )
        assert seen == [("StrictHostKeyChecking=yes",)]
        assert "host key not in known_hosts" in log_text

    def test_changed_key_says_how_to_clear_it(self, tmp_path):
        stderr = (
            "@@@@@@@@@@@\n@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n@@@@@@@@@@@\n"
            "Host key verification failed."
        )
        _, log_text = self._run(tmp_path, stderr, "-k")
        assert "remove the old key with `ssh-keygen -R gpu-node`" in log_text
        assert "--ask-password" not in log_text.split("host key changed")[1].splitlines()[0]

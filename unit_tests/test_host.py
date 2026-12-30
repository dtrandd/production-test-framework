# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for running commands on this machine or over ssh."""

import subprocess
from unittest.mock import patch

import pytest

from production_test_framework.docker import force_remove_container
from production_test_framework.host import SSH_OPTIONS, Host, PasswordHost, describe_ssh_failure, is_auth_failure
from production_test_framework.ssh import CommandResult


def _patched(*results):
    return patch("production_test_framework.host.run_command", side_effect=list(results))


class TestAddress:
    @pytest.mark.parametrize("address", ["localhost", "127.0.0.1", "::1", "", "  "])
    def test_loopback_and_empty_are_this_machine(self, address):
        assert Host(address).local

    def test_the_user_is_not_part_of_the_hostname(self):
        host = Host("alice@gpu-node")
        assert (host.hostname, host.local, str(host)) == ("gpu-node", False, "alice@gpu-node")


class TestArgv:
    def test_runs_as_is_locally(self):
        assert Host().argv(["nvidia-smi", "-L"]) == ["nvidia-smi", "-L"]

    def test_wraps_in_batch_mode_ssh_remotely(self):
        argv = Host("gpu-node").argv(["docker", "run", "--gpus", '"device=0,1"', "image"])
        assert argv[: 1 + len(SSH_OPTIONS)] == ["ssh", *SSH_OPTIONS]
        assert "BatchMode=yes" in argv
        assert argv[-2:] == ["gpu-node", "docker run --gpus '\"device=0,1\"' image"]

    def test_adds_ssh_options_before_the_address(self):
        argv = Host("alice@node", ssh_options=["IdentityFile=/tmp/k", "StrictHostKeyChecking=accept-new"]).argv(
            ["true"]
        )
        tail = argv[1 + len(SSH_OPTIONS) :]
        assert tail == ["-o", "IdentityFile=/tmp/k", "-o", "StrictHostKeyChecking=accept-new", "alice@node", "true"]

    def test_own_connection_skips_multiplexing(self):
        argv = Host("alice@node").argv(["tcpdump"], shared_connection=False)
        assert "ControlPath=none" in argv and "ControlMaster=auto" not in argv
        assert "BatchMode=yes" in argv and argv[-2:] == ["alice@node", "tcpdump"]

    def test_shell_passes_arguments_positionally(self):
        with _patched(CommandResult(0, "", "")) as run:
            Host().shell('echo "$1"', "a b")
        assert run.call_args.args[0] == ["sh", "-c", 'echo "$1"', "sh", "a b"]


class TestAccess:
    def test_this_machine_needs_no_ssh(self):
        with _patched() as run:
            assert Host().access_problem() is None
        run.assert_not_called()

    def test_passwordless_ssh_passes(self):
        with _patched(CommandResult(0, "", "")):
            assert Host("gpu-node").access_problem() is None

    def test_a_password_prompt_says_to_copy_the_key(self):
        with _patched(CommandResult(255, "", "alice@gpu-node: Permission denied (publickey,password).")):
            problem = Host("alice@gpu-node").access_problem()
        assert "`ssh -o BatchMode=yes alice@gpu-node true` failed (alice@gpu-node: Permission denied" in problem
        assert problem.endswith("Run `ssh-copy-id alice@gpu-node`, then run again.")

    def test_a_changed_host_key_says_how_to_clear_it(self):
        with _patched(CommandResult(255, "", "@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @")):
            assert "ssh-keygen -R gpu-node" in Host("alice@gpu-node").access_problem()


class TestSharedConnection:
    def test_share_connection_off_never_starts_a_control_master(self):
        argv = Host("gpu-node", share_connection=False).argv(["true"])
        assert "ControlPath=none" in argv and "ControlMaster=auto" not in argv

    def test_shared_by_default(self):
        assert "ControlMaster=auto" in Host("gpu-node").argv(["true"])


class TestRemoteQueries:
    def test_free_bytes_from_df_in_kib(self):
        with _patched(CommandResult(0, "2048", "")):
            assert Host("gpu-node").free_bytes("/data/hf") == 2 * 1024 * 1024

    def test_free_bytes_unknown_when_df_fails(self):
        with _patched(CommandResult(1, "", "df: not found")):
            assert Host("gpu-node").free_bytes("/data/hf") is None

    def test_free_bytes_locally_from_the_nearest_existing_parent(self, tmp_path):
        assert Host().free_bytes(str(tmp_path / "not" / "yet")) > 0

    def test_unset_variable_is_none(self):
        with _patched(CommandResult(1, "", "")):
            assert Host("gpu-node").getenv("HF_HOME") is None

    def test_write_file_sends_the_text_on_stdin(self):
        with _patched(CommandResult(0, "", "")) as run:
            Host("gpu-node").write_file("/home/alice/proxy.py", "print(1)\n")
        assert run.call_args.kwargs["stdin_data"] == "print(1)\n"
        assert run.call_args.args[0][-1].endswith("/home/alice/proxy.py")


class TestDockerOnAHost:
    def test_force_remove_runs_on_the_host(self):
        with patch("production_test_framework.docker.subprocess.run") as run:
            run.return_value.returncode = 0
            assert force_remove_container("agentx-vllm-1-0", host=Host("gpu-node"))
        argv = run.call_args.args[0]
        assert argv[0] == "ssh" and argv[-1] == "docker rm --force agentx-vllm-1-0"


class TestForceRemove:
    @staticmethod
    def _completed(returncode, stderr=""):
        return subprocess.CompletedProcess([], returncode, "", stderr)

    def test_retries_a_container_still_dying_after_its_kill(self):
        slow = self._completed(
            1, "could not kill container: tried to kill container, but did not receive an exit event"
        )
        with (
            patch("production_test_framework.docker.subprocess.run", side_effect=[slow, self._completed(0)]) as run,
            patch("production_test_framework.docker.time.sleep"),
        ):
            assert force_remove_container("agentx-vllm-1-0")
        assert run.call_count == 2

    def test_a_missing_container_is_already_removed(self):
        with patch(
            "production_test_framework.docker.subprocess.run",
            return_value=self._completed(1, "Error: No such container: x"),
        ):
            assert force_remove_container("x")

    def test_gives_up_on_a_dying_container_at_the_timeout(self):
        dying = self._completed(1, "removal of container x is already in progress")
        with patch("production_test_framework.docker.subprocess.run", return_value=dying) as run:
            assert not force_remove_container("x", timeout=0.5)
        run.assert_called_once()

    def test_other_failures_are_not_retried(self):
        failed = self._completed(1, "Cannot connect to the Docker daemon")
        with patch("production_test_framework.docker.subprocess.run", return_value=failed) as run:
            assert not force_remove_container("x")
        run.assert_called_once()


class TestPasswordHost:
    def test_runs_commands_through_paramiko_with_the_password(self):
        with patch("production_test_framework.host.SSHExecutor") as executor:
            executor.return_value.run.return_value = CommandResult(0, "ok", "")
            host = PasswordHost("gpu-node", "s3cret", username="gpuadmin")
            assert host.shell("echo $1", "hi", timeout=5).stdout == "ok"
        config = executor.call_args.args[0]
        assert (config.host, config.remote_user, executor.call_args.kwargs) == (
            "gpu-node",
            "gpuadmin",
            {"password": "s3cret", "check_known_hosts": True},
        )
        assert executor.return_value.run.call_args.args[0] == "sh -c 'echo $1' sh hi"
        assert executor.return_value.run.call_args.kwargs["timeout"] == 5

    def test_user_from_the_address(self):
        with patch("production_test_framework.host.SSHExecutor") as executor:
            host = PasswordHost("gpuadmin@gpu-node", "s3cret")
        assert executor.call_args.args[0].remote_user == "gpuadmin"
        assert (host.hostname, host.local) == ("gpu-node", False)


class TestIsAuthFailure:
    @pytest.mark.parametrize(
        "stderr",
        [
            "user@gpu-node: Permission denied (publickey,password).",
            "Received disconnect from 192.0.2.1 port 22:2: Too many authentication failures",
            "Failed to connect to gpu-node: Authentication failed.",
        ],
    )
    def test_refused_credentials(self, stderr):
        assert is_auth_failure(CommandResult(255, "", stderr))

    @pytest.mark.parametrize(
        "stderr",
        [
            "Host key verification failed.",
            "ssh: connect to host gpu-node port 22: Connection refused",
            "Command timed out after 120s",
            "",
        ],
    )
    def test_other_failures(self, stderr):
        assert not is_auth_failure(CommandResult(255, "", stderr))

    def test_success_is_not_a_failure(self):
        assert not is_auth_failure(CommandResult(0, "Permission denied in output", ""))


class TestDescribeSshFailure:
    @pytest.mark.parametrize(
        ("result", "reason"),
        [
            (
                CommandResult(255, "", "@@@\n@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @\n"),
                "host key changed; if gpu-node was reinstalled, remove the old key with `ssh-keygen -R gpu-node`",
            ),
            (CommandResult(255, "", "Host key verification failed.\n"), "host key not in known_hosts"),
            (CommandResult(255, "", "debug\nssh: connect to host gpu-node port 22: No route to host"), "No route"),
            (CommandResult(3, "", ""), "exit status 3"),
        ],
    )
    def test_reasons(self, result, reason):
        assert reason in describe_ssh_failure(result, "gpu-node")

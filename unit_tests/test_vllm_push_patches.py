# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""Unit tests for building vLLM and vllm-router images with the NIXL push patches."""

from pathlib import PurePosixPath

import pytest

from production_test_framework.ssh import CommandResult
from production_test_framework.vllm.push_patches import (
    HEARTBEAT_PATCH_DIR,
    ROUTER_PATCH_DIR,
    PushPatchError,
    push_heartbeat_image,
    push_router_image,
)

OK = CommandResult(0, "", "")
#: A legacy docker build of a vLLM image with no patch: the step's output on stdout.
NO_PATCH = CommandResult(1, "Step 5/5\nNo NIXL push heartbeat patch for vLLM 0.19.0", "returned a non-zero code: 1")


class FakeHost:
    """A host whose docker has the patched image or not, and whose build and writes succeed or not."""

    def __init__(self, present=False, built=True, written=True):
        self.present, self.built, self.written_ok = present, built, written
        self.commands: list[list[str]] = []
        self.written: dict[str, str] = {}

    def __str__(self):
        return "gpu-node"

    def run(self, command, timeout=60, stdin_data=None):
        self.commands.append(command)
        if command[:3] == ["docker", "image", "inspect"]:
            return OK if self.present else CommandResult(1, "", "No such image")
        if command[:2] == ["docker", "build"]:
            return OK if self.built else NO_PATCH
        return OK

    def write_file(self, path, text):
        if not self.written_ok:
            return CommandResult(1, "", "No space left on device")
        self.written[path] = text
        return OK

    def builds(self):
        return [command for command in self.commands if command[:2] == ["docker", "build"]]


def test_the_patched_image_is_built_from_the_base():
    host = FakeHost()
    image = push_heartbeat_image(host, "vllm/vllm-openai:v0.35.0")
    assert image.startswith("vllm-push-heartbeat:vllm-vllm-openai-v0.35.0-")
    (build,) = host.builds()
    assert build[build.index("--build-arg") + 1] == "BASE=vllm/vllm-openai:v0.35.0"
    assert build[build.index("-t") + 1] == image
    context = build[-1]
    assert {str(PurePosixPath(path).parent) for path in host.written} == {context}
    assert {PurePosixPath(path).name for path in host.written} == {
        p.name for p in HEARTBEAT_PATCH_DIR.iterdir() if p.is_file()
    }
    assert host.commands[-1] == ["rm", "-rf", context]


def test_a_patched_image_already_built_is_reused():
    host = FakeHost(present=True)
    push_heartbeat_image(host, "vllm/vllm-openai:v0.34.0")
    assert host.builds() == [] and host.written == {}


def test_each_base_gets_its_own_image():
    assert len({push_heartbeat_image(FakeHost(), base) for base in ("a:v0.34.0", "b:v0.34.0")}) == 2


def test_a_failed_build_says_why():
    with pytest.raises(PushPatchError, match="No NIXL push heartbeat patch for vLLM 0.19.0"):
        push_heartbeat_image(FakeHost(built=False), "vllm/vllm-openai:v0.19.0")


def test_a_failed_write_stops_the_build_and_cleans_up():
    host = FakeHost(written=False)
    with pytest.raises(PushPatchError, match="No space left on device"):
        push_heartbeat_image(host, "vllm/vllm-openai:v0.34.0")
    assert host.builds() == []
    assert host.commands[-1][:2] == ["rm", "-rf"]


def test_each_vllm_version_with_nixl_push_has_its_patch():
    assert sorted(p.name for p in HEARTBEAT_PATCH_DIR.glob("*.patch")) == [
        "vllm-0.34.0-push-heartbeat.patch",
        "vllm-0.35.0-push-heartbeat.patch",
    ]


def test_the_router_is_rebuilt_at_its_base_images_version():
    host = FakeHost()
    image = push_router_image(host, "vllm/vllm-router:v0.1.17")
    assert image.startswith("vllm-router-push:vllm-vllm-router-v0.1.17-")
    (build,) = host.builds()
    args = [build[i + 1] for i, part in enumerate(build) if part == "--build-arg"]
    assert args == ["BASE=vllm/vllm-router:v0.1.17", "REF=v0.1.17"]
    assert {PurePosixPath(path).name for path in host.written} == {
        p.name for p in ROUTER_PATCH_DIR.iterdir() if p.is_file()
    }


def test_a_router_without_a_tag_is_rebuilt_at_latest():
    host = FakeHost()
    push_router_image(host, "registry:5000/vllm-router")
    (build,) = host.builds()
    assert "REF=latest" in build


def test_a_router_version_with_no_patch_fails():
    host = FakeHost(built=False)
    with pytest.raises(PushPatchError, match="vllm/vllm-router:v0.1.9 with the NIXL learning-turn patch"):
        push_router_image(host, "vllm/vllm-router:v0.1.9")


def test_each_router_version_has_its_patch():
    assert sorted(p.name for p in ROUTER_PATCH_DIR.glob("*.patch")) == ["vllm-router-v0.1.17-nixl-learning-turn.patch"]

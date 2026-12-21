# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
vLLM and vllm-router images patched so NIXL push does not hang.

- In vLLM 0.34 and 0.35, decode names a request in its push heartbeats by the router's id, not by
  prefill's, so prefill's lease on the request's KV cache (kv_lease_duration, 30 s) expires while
  the request waits on decode, and the request never gets its KV cache. HEARTBEAT_PATCH_DIR holds
  a patch for each of those versions and a Dockerfile that applies the one for its base image's.
- vllm-router 0.1.17 learns whether a prefill pushes only from a finished prefill, so until then
  it sends that prefill's requests one at a time and the rest to prefill and decode at once. Mixed
  under KV-cache pressure, they deadlock: prefill holds finished requests that decode has no room
  for, while decode holds blocks for requests that prefill has no room to start. ROUTER_PATCH_DIR
  holds a patch, for each router version, that has one request learn the mode while the others
  wait, and a Dockerfile that rebuilds the router binary of its base image's version with it.
  The deployment patches only the default router image; one it is given runs as it is.
"""

import hashlib
import logging
import os
import re
from pathlib import Path

from production_test_framework.docker import docker_argv
from production_test_framework.host import Host

__all__ = [
    "BUILD_TIMEOUT",
    "HEARTBEAT_PATCH_DIR",
    "ROUTER_PATCH_DIR",
    "PushPatchError",
    "push_heartbeat_image",
    "push_router_image",
]

_log = logging.getLogger(__name__)

HEARTBEAT_PATCH_DIR = Path(__file__).parent / "push_heartbeat_patches"
ROUTER_PATCH_DIR = Path(__file__).parent / "push_router_patches"

#: Seconds allowed to build a patched image, which includes pulling its base and, for the router,
#: compiling it.
BUILD_TIMEOUT = 3600


class PushPatchError(RuntimeError):
    """A patched image could not be built."""


def push_heartbeat_image(host: Host, base: str) -> str:
    """
    *base*, a vLLM image, with the NIXL push heartbeat patch for its vLLM version, built on *host*
    unless it is there already. Raises :class:`PushPatchError` when the build fails, as for a vLLM
    version with no patch.
    """
    return _patched_image(host, base, "vllm-push-heartbeat", HEARTBEAT_PATCH_DIR, "NIXL push heartbeat", {})


def push_router_image(host: Host, base: str) -> str:
    """
    *base*, a vllm-router image, with its binary rebuilt from the router's source at *base*'s tag
    with the NIXL learning-turn patch for that version, built on *host* unless it is there
    already. Raises :class:`PushPatchError` when the build fails, as for a version with no patch.
    """
    ref = base.rsplit(":", 1)[1] if ":" in base.rsplit("/", 1)[-1] else "latest"
    return _patched_image(host, base, "vllm-router-push", ROUTER_PATCH_DIR, "NIXL learning-turn", {"REF": ref})


def _patched_image(host: Host, base: str, repository: str, patch_dir: Path, patch: str, args: dict[str, str]) -> str:
    """
    *base* built on *host* from *patch_dir*'s Dockerfile, unless it is there already. Its tag names
    *base* and the patch files, so editing them builds it again.
    """
    files = {path.name: path.read_text() for path in sorted(patch_dir.iterdir()) if path.is_file()}
    digest = hashlib.sha256(repr((base, sorted(files.items()))).encode()).hexdigest()[:12]
    image = f"{repository}:{re.sub(r'[^A-Za-z0-9_.-]', '-', base)[:100]}-{digest}"
    if host.run(docker_argv("image", "inspect", image)).success:
        return image
    _log.info("Building %s: %s with the %s patch", image, base, patch)
    context = f"/tmp/{repository}-{digest}-{os.getpid()}"
    try:
        for name, text in files.items():
            if not (written := host.write_file(f"{context}/{name}", text)).success:
                raise PushPatchError(f"could not write {context}/{name} on {host}: {written.stderr}")
        build_args = [arg for key, value in {"BASE": base, **args}.items() for arg in ("--build-arg", f"{key}={value}")]
        built = host.run(docker_argv("build", *build_args, "-t", image, context), timeout=BUILD_TIMEOUT)
    finally:
        host.run(["rm", "-rf", context])
    if not built.success:
        # The legacy builder prints a step's output on stdout, BuildKit on stderr.
        output = "\n".join([*built.stdout.splitlines()[-10:], *built.stderr.splitlines()[-10:]])
        raise PushPatchError(f"could not build {base} with the {patch} patch:\n{output}")
    return image

# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""
vLLM images patched so NIXL push heartbeats renew prefill's KV lease.

In vLLM 0.34 and 0.35, decode names a request in its push heartbeats by the router's id, not by
prefill's, so prefill's lease on the request's KV cache (kv_lease_duration, 30 s) expires while
the request waits on decode, and the request never gets its KV cache. PATCH_DIR holds a patch for
each of those versions and a Dockerfile that applies the one for its base image's version.
"""

import hashlib
import logging
import os
import re
from pathlib import Path

from production_test_framework.docker import docker_argv
from production_test_framework.host import Host

__all__ = ["BUILD_TIMEOUT", "PATCH_DIR", "PushHeartbeatError", "push_heartbeat_image"]

_log = logging.getLogger(__name__)

PATCH_DIR = Path(__file__).parent / "push_heartbeat_patches"

#: Seconds allowed to build the patched image, which includes pulling its base.
BUILD_TIMEOUT = 3600


class PushHeartbeatError(RuntimeError):
    """The patched image could not be built."""


def push_heartbeat_image(host: Host, base: str) -> str:
    """
    *base* with the NIXL push heartbeat patch for its vLLM version, built on *host* unless it is
    there already. Its tag names *base* and the patch files, so editing them builds it again.
    Raises :class:`PushHeartbeatError` when the build fails, as for a vLLM version with no patch.
    """
    files = {path.name: path.read_text() for path in sorted(PATCH_DIR.iterdir()) if path.is_file()}
    digest = hashlib.sha256(repr((base, sorted(files.items()))).encode()).hexdigest()[:12]
    image = f"vllm-push-heartbeat:{re.sub(r'[^A-Za-z0-9_.-]', '-', base)[:100]}-{digest}"
    if host.run(docker_argv("image", "inspect", image)).success:
        return image
    _log.info("Building %s: %s with the NIXL push heartbeat patch", image, base)
    context = f"/tmp/vllm-push-heartbeat-{digest}-{os.getpid()}"
    try:
        for name, text in files.items():
            if not (written := host.write_file(f"{context}/{name}", text)).success:
                raise PushHeartbeatError(f"could not write {context}/{name} on {host}: {written.stderr}")
        build = docker_argv("build", "--build-arg", f"BASE={base}", "-t", image, context)
        built = host.run(build, timeout=BUILD_TIMEOUT)
    finally:
        host.run(["rm", "-rf", context])
    if not built.success:
        # The legacy builder prints a step's output on stdout, BuildKit on stderr.
        output = "\n".join([*built.stdout.splitlines()[-10:], *built.stderr.splitlines()[-10:]])
        raise PushHeartbeatError(f"could not build {base} with the NIXL push heartbeat patch:\n{output}")
    return image

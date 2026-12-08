# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The read-only script discovery runs on every host in one SSH session, and the splitter for its output."""

import re

from ...host import Host
from ...ssh import CommandResult

__all__ = ["PROBE_SCRIPT", "probe_host", "split_sections"]

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("HOSTNAME", "hostname"),
    ("KERNEL", "uname -r"),
    ("OS_RELEASE", "cat /etc/os-release"),
    ("SSH_CONNECTION", 'echo "$SSH_CONNECTION"'),
    ("LSCPU", "lscpu -J || lscpu"),
    ("MEMINFO", "grep MemTotal /proc/meminfo"),
    ("LSPCI", "lspci -Dnn"),
    ("NVIDIA_SMI_VERSION", "$T nvidia-smi --version || $T nvidia-smi"),
    ("NVIDIA_PROC", "cat /proc/driver/nvidia/version"),
    (
        "NVIDIA_GPUS",
        "$T nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv,noheader,nounits",
    ),
    ("AMD_SMI_VERSION", "$T amd-smi version"),
    ("AMD_SMI_STATIC", "$T amd-smi static --asic --vram --bus --json"),
    (
        "ROCM_SMI",
        "command -v amd-smi >/dev/null || $T rocm-smi --showproductname --showmeminfo vram --showbus --json",
    ),
    ("AMDGPU_VERSION", "cat /sys/module/amdgpu/version || modinfo -F version amdgpu"),
    ("ROCM_VERSION", "cat /opt/rocm/.info/version"),
    ("HIP", "hipconfig --version"),
    ("CUDA_JSON", "cat /usr/local/cuda/version.json"),
    ("NVCC", "nvcc --version"),
    ("LDCONFIG", "ldconfig -p | grep -E 'libnccl|libcudnn|librccl|libibverbs'"),
    (
        "NCCL_H",
        "grep -hE '^#define NCCL_(MAJOR|MINOR|PATCH) ' /usr/include/nccl.h /usr/local/cuda/include/nccl.h",
    ),
    (
        "CUDNN_H",
        "grep -hE '^#define CUDNN_(MAJOR|MINOR|PATCHLEVEL) ' /usr/include/cudnn_version.h "
        "/usr/include/*/cudnn_version*.h /usr/local/cuda/include/cudnn_version.h",
    ),
    (
        "PACKAGES",
        "if command -v dpkg-query >/dev/null; then dpkg-query -W -f '${db:Status-Abbrev} ${Package} ${Version}\\n' "
        "'libnccl2' 'libcudnn*' 'rccl' 'rdma-core' 'nvidia-container-toolkit' 'amd-container-toolkit' "
        "'datacenter-gpu-manager*' 'nvidia-fabricmanager*'; "
        "else rpm -qa --qf 'ii %{NAME} %{VERSION}-%{RELEASE}\\n' "
        "'libnccl' 'libcudnn*' 'rccl' 'rdma-core' 'nvidia-container-toolkit' 'amd-container-toolkit' "
        "'datacenter-gpu-manager*' 'nvidia-fabric-manager*'; fi",
    ),
    ("OFED", "ofed_info -s"),
    ("DOCKER", "docker --version"),
    ("CONTAINERD", "containerd --version"),
    ("NVIDIA_CTK", "nvidia-ctk --version"),
    ("AMD_CTK", "amd-ctk --version"),
    ("FABRIC_MANAGER", "nv-fabricmanager --version"),
    ("DCGM", "dcgmi --version"),
    ("IP_ADDR", "ip -j addr"),
    ("IP_ROUTE", "ip -j route"),
    (
        "NET_SYSFS",
        'for d in /sys/class/net/*; do [ -e "$d" ] || continue; n=${d##*/}; '
        'if [ -e "$d/device" ]; then p=phys; else p=virt; fi; '
        'echo "$n $(cat "$d/speed" 2>/dev/null || echo -) $p"; done',
    ),
    (
        "RDMA",
        'for r in /sys/class/infiniband/*; do for n in "$r"/device/net/*; do '
        '[ -e "$n" ] && echo "${r##*/} ${n##*/}"; done; done',
    ),
    ("LLDP", "$T lldpctl -f json || $T sudo -n lldpctl -f json"),
    ("BMC", "$T sudo -n ipmitool lan print"),
)

_PREAMBLE = (
    'export LC_ALL=C PATH="$PATH:/sbin:/usr/sbin:/usr/local/sbin:/usr/local/cuda/bin:/opt/rocm/bin"; '
    "T=; command -v timeout >/dev/null 2>&1 && T='timeout 15'; "  # bounds the tools that hang on a bad GPU or BMC
)

#: Runs under ``sh -c``; prints ``===NAME===`` before each section's output and always exits 0.
PROBE_SCRIPT = _PREAMBLE + "".join(f"echo '==={name}==='; {{ {cmd}; }} 2>/dev/null; " for name, cmd in _SECTIONS)
PROBE_SCRIPT += "exit 0"

_MARKER = re.compile(r"^===([A-Z_]+)===$", re.MULTILINE)


def split_sections(output: str) -> dict[str, str]:
    """The probe's output keyed by section name, each stripped; sections that printed nothing are empty."""
    sections: dict[str, str] = {}
    matches = list(_MARKER.finditer(output))
    for match, following in zip(matches, [*matches[1:], None], strict=True):
        end = following.start() if following else len(output)
        sections[match.group(1)] = output[match.end() : end].strip()
    return sections


def probe_host(host: Host, timeout: int = 120) -> tuple[dict[str, str], CommandResult]:
    """Run the probe on *host*: its sections (empty when it could not run) and the raw result."""
    result = host.shell(PROBE_SCRIPT, timeout=timeout)
    return (split_sections(result.stdout) if result.success else {}), result

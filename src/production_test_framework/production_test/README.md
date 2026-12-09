# Production test

`production-test` is the command-line frontend of the production test for GPU clusters.
It runs a sequence of stages against the cluster and shows each step's state live.
The first stage, **discover**, finds out what the cluster is made of and writes it down
as a cluster inventory for you to review. Later stages will test the cluster that the
inventory describes.

Run the commands below from the root of the repository.

## Table of contents

- [Quick start](#quick-start)
- [Detailed setup and usage](#detailed-setup-and-usage)
  - [Prerequisites on the hosts](#prerequisites-on-the-hosts)
    - [Host keys](#host-keys)
    - [Hosts with different credentials](#hosts-with-different-credentials)
  - [What discovery finds](#what-discovery-finds)
  - [Run it with uv](#run-it-with-uv)
  - [Review and complete the inventory](#review-and-complete-the-inventory)
  - [Configuration](#configuration)
  - [Run it from the Docker image](#run-it-from-the-docker-image)

## Quick start

1. Make sure you can SSH to every node without a password, with a key or an SSH agent:
   `ssh -o BatchMode=yes <user>@<node> true` must succeed.
2. Install the package:

   ```bash
   uv sync
   ```

3. Discover the cluster, naming the nodes or a network to sweep for SSH:

   ```bash
   uv run production-test discover --host <node-1> --host <node-2> --user <user>
   uv run production-test discover --cidr <network>/<prefix> --user <user>
   ```

4. Open `results/production-test/discovered-inventory.yaml` and replace every `CHANGEME`.
   The header of the file lists what else to review.
5. Validate the inventory:

   ```bash
   uv run production-test inventory validate results/production-test/discovered-inventory.yaml
   ```

To run discovery from the Docker image instead of uv:

```bash
docker run --rm -it \
  -e SSH_AUTH_SOCK=/tmp/ssh-agent/socket -v $SSH_AUTH_SOCK:/tmp/ssh-agent/socket \
  -v $(pwd):/work production-test-framework \
  discover --host <node-1> --user <user> -o /work/results
```

The sections below cover each step in detail.

## Detailed setup and usage

### Prerequisites on the hosts

- SSH from where you run the tool. By default it must be passwordless, with a key or
  an SSH agent: every command runs with `BatchMode=yes`, so ssh fails instead of
  prompting. For hosts that only accept a password, see
  [Hosts with different credentials](#hosts-with-different-credentials).
- Linux, with `iproute2` (for `ip -j`) and `util-linux` (for `lscpu`).
- Optional:
  - `lldpd`, to find switch ports;
  - `pciutils`, to find GPUs whose driver is missing;
  - passwordless `sudo`, for the BMC address.

#### Host keys

A host key seen for the first time is accepted and saved to `~/.ssh/known_hosts`, as
`StrictHostKeyChecking=accept-new` does, so new nodes need no setup. A host whose key
differs from the saved one is refused, and is not sent a password. If the node was
reinstalled, remove its old key with `ssh-keygen -R <host>` and run again. To check
host keys strictly instead, set `StrictHostKeyChecking=yes` in `ssh.options`.

#### Hosts with different credentials

Some clusters mix logins, for example a control plane that takes SSH keys and GPU
workers that take only a username and password. Add `--ask-password` (or `-k`, or
`ssh.askPassword: true` in the run config):

```bash
uv run production-test discover -k --host <control-plane> --cidr <worker-network>/<prefix> --user <user>
```

1. Every host is first tried with key or agent authentication, as usual.
2. If some hosts refuse it, the live table pauses and lists them. You are asked for a
   username and a password (the password is not shown), and those hosts are retried with them.
3. If some hosts still refuse, you are asked again for just those hosts. This covers
   groups of machines with different logins. Leave the username empty, or press Ctrl-D,
   to skip the rest.

Notes:
- Prompting needs a terminal for both input and output. With the Docker image, run
  `docker run -it`. Without one, hosts that refuse key authentication are reported as not reached.
- The password is only kept in memory. It is not logged, and not written to any output file.
- Host keys are checked the same way for key and password logins; see [Host keys](#host-keys).
- Probes that need `sudo -n` (the BMC address, and LLDP where it needs root) only work
  when sudo needs no password; otherwise those fields are left empty.

### What discovery finds

Discovery logs in to every host over SSH and runs one read-only probe script there.
Each tool the script calls is optional: when a tool is missing, its fields stay empty.

| Area | What is collected | From |
| --- | --- | --- |
| CPU and memory | Model, vendor, sockets, cores, threads, max clock; total RAM | `lscpu`, `/proc/meminfo` |
| GPUs (NVIDIA and AMD) | Vendor, model, VRAM, PCI address. A GPU without a working driver is still listed, with a warning | `nvidia-smi`, `amd-smi` (or `rocm-smi`), `lspci` |
| Network interfaces | Name, MAC, IPv4 addresses, link state (up, no carrier, admin down), link speed, RDMA device; each classified as frontend or backend | `ip -j`, `/sys/class/net`, `/sys/class/infiniband` |
| Subnets | Each network that interfaces have addresses in, with its role | Interface addresses |
| Switches | Switch name, management address, likely type, software version, the port each NIC is cabled to, and that port's state (up, down, admin down). With `discovery.querySwitches`: also model, serial number, and firmware version | `lldpctl` on the hosts; optionally the switches themselves |
| Drivers and libraries | Version, or `null` if not installed: NVIDIA driver, CUDA, NCCL, cuDNN, amdgpu driver, ROCm, HIP, RCCL, OFED, rdma-core, container runtime, NVIDIA/AMD container toolkits, Fabric Manager, DCGM | Tool `--version` output, headers, `ldconfig`, `dpkg`/`rpm` |
| BMC address | IPv4 address of the BMC | `sudo -n ipmitool lan print`, if passwordless sudo is available |

Interfaces are classified in this order:

1. Networks you name in `discovery.frontendCidrs` / `discovery.backendCidrs`.
2. MACs an existing inventory already lists.
3. The NIC that carries the SSH session or the default route is **frontend**.
4. A NIC with an RDMA device, or a physical NIC of 100 Gb/s or more, is **backend**.

Anything else is left out and named in the review notes. Container, bridge-member and
other virtual interfaces are ignored.

### Run it with uv

```bash
uv sync
uv run production-test discover --host gpu-node-01 --host gpu-node-02 --user ubuntu
uv run production-test discover --cidr 198.51.100.0/24 --user ubuntu   # sweep for SSH
uv run production-test discover -c examples/production-test.yaml       # from a config file
```

When the run ends, it prints three tables:
- **Discovered hosts**: CPU, memory, GPUs and interface counts for each host, any frontend or
  backend NIC whose link is down, and the hosts not reached.
- **Switches**: each switch in the inventory, with its type, management IP, model and software
  version (from the switch when it was queried, else the OS version its LLDP announces), how it was found,
  how many host NICs are cabled to it, which networks those NICs are on, and whether its
  credentials are set.
- **Topology**: which switch port each host NIC is cabled to, with the state of both ends
  (only when links were found). The switch port state needs `discovery.querySwitches`.

A frontend or backend NIC whose link is down, or a cabled switch port that is down, is a
review note in the inventory and makes the discover stage end in `warn`.

Each run writes to `results/production-test/` (change it with `-o`):

| File | Contents |
| --- | --- |
| `discovered-inventory.yaml` | The cluster inventory to review |
| `discovered-inventory.yaml.bak` | The previous inventory, when a new run changed it |
| `discovery.json` | The raw probe output and parsed facts for each host; for each switch, its LLDP description and the status and port states read from it |
| `topology.dot`, `topology.mmd` | The host-to-switch cabling, as Graphviz and Mermaid (only when links were found) |
| `production-test.log` | The full log, at DEBUG level |

Exit codes:
- `0`: the run passed. Warnings are allowed.
- `1`: a stage failed, or no host could be reached.
- `2`: the configuration or the command line is wrong.

### Review and complete the inventory

The inventory uses the cluster configuration format in
[`cluster_config.py`](../cluster_config.py).

Discovery cannot know credentials or the OS image, so it writes those as `CHANGEME`.
The loader refuses any file that still holds `CHANGEME`. The header of the file lists:
- how many placeholders are left;
- every interface that was left out, and why;
- every disagreement with an existing inventory.

To complete it:

1. Replace each `CHANGEME`. Prefer `!ENV ${VAR}` for secrets, for example
   `password: !ENV ${BMC_PASSWORD}`.
2. Correct any wrong values, and delete entries that do not apply, such as a switch you do not manage.
3. Validate the file:

```bash
uv run production-test inventory validate results/production-test/discovered-inventory.yaml
```

A new run that finds something different keeps the previous file as
`discovered-inventory.yaml.bak`. To refresh an inventory you have already edited, pass it
back with `--inventory cluster.yaml`. Discovery then:
- probes the machines it lists;
- keeps every value the file sets, `!ENV` tags included;
- fills only fields the file leaves empty or as `CHANGEME`;
- names every disagreement in the header.

With `--query-switches`, discovery also reads the MAC address tables of the switches
listed in the inventory. This places NICs on switch ports on hosts that do not run lldpd.

### Configuration

All settings are optional. They are read from a YAML file (`-c`), then from
command-line flags, then from `--set key.path=value` overrides. Each source overrides
the one before. [`examples/production-test.yaml`](../../../examples/production-test.yaml) shows every key.
Keys are camelCase, in the file and in `--set` (for example `discovery.querySwitches`).

```bash
uv run production-test discover -c run.yaml --set ssh.concurrency=32 --set discovery.backendCidrs='[203.0.113.0/24]'
```

`production-test run` runs every stage listed in `stages`, in order. `--stage NAME`
selects stages. A failed stage skips the stages after it. On a terminal, the status is
a live table. Without a terminal (CI, or `docker run` without `-t`), or with
`--no-live`, each state change is logged on its own line instead.

### Run it from the Docker image

Arguments given to the container are passed to `production-test`:

```bash
docker run --rm -it \
  -e SSH_AUTH_SOCK=/tmp/ssh-agent/socket \
  -v $SSH_AUTH_SOCK:/tmp/ssh-agent/socket \
  -v $(pwd):/work \
  production-test-framework \
  discover -c /work/production-test.yaml -o /work/results
```

- Use the SSH agent, as above, or mount a key outside `~/.ssh` (for example at
  `/work/id_ed25519`, mode 600). Then add `IdentityFile=/work/id_ed25519` to
  `ssh.options`.
- Do not mount a read-only directory over `/home/appuser/.ssh`: SSH saves the host keys it
  learns there, so that directory must stay writable.
- The container starts with an empty `known_hosts`, so every host is new on each run. To
  keep host keys between runs, mount a writable directory at `/home/appuser/.ssh`.

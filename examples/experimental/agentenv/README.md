# RL on AgentENV sandboxes

[AgentENV](https://github.com/kvcache-ai/AgentENV) is a self-hosted platform
for running agent environments at scale on Firecracker microVMs, built by the
Kimi K3 team: snapshot-backed sandboxes boot or resume in well under a second,
per-task OCI images load on demand, and its native API **is** the E2B API — so
Miles drives it through the standard `e2b` SDK with no AgentENV-specific code.

AgentENV plugs in wherever E2B does. This page covers what is specific to
AgentENV — deploying a server and pointing the SDK at it — then trains
Terminal-Bench-2 GRPO through the [OpenEnv](../openenv/README.md) recipe on
AgentENV sandboxes.

## 1. Deploy an AgentENV server

Requirements: a Linux host with `/dev/kvm` (bare metal, or a VM with nested
virtualization) and kernel 6.8+. We validated on an AWS `m7i.metal-24xl`
running Ubuntu 22.04 with the 6.8 HWE kernel.

```bash
# ublk is in linux-modules-extra on stock cloud kernels
sudo apt-get install -y linux-modules-extra-$(uname -r) && sudo modprobe ublk_drv

# host prerequisites + server container (Ubuntu 24.04 hosts can use the
# native install script instead; see the AgentENV README)
curl -fsSL https://raw.githubusercontent.com/kvcache-ai/AgentENV/main/scripts/docker-setup.sh | sudo bash
docker run -d --name aenv --privileged -v /dev:/dev -p 8000:8000 -p 80:8000 \
  -e AENV_SANDBOX_PROXY_DOMAINS=<ip-with-dashes>.sslip.io \
  ghcr.io/kvcache-ai/aenv-server:latest
curl -sf http://127.0.0.1:8000/health
```

`AENV_SANDBOX_PROXY_DOMAINS` enables the host-based data-plane URLs that the
SDK's `get_host(port)` returns (`{port}-{sandboxID}.{domain}`). The domain
must wildcard-resolve to the server; [sslip.io](https://sslip.io) does that
with zero DNS setup (e.g. `203-0-113-10.sslip.io` for a server at
203.0.113.10). Those URLs carry no port, so also publish the server on
port 80 (`-p 80:8000`) unless you front it with a proxy on 80/443.

AgentENV does not enforce API keys yet — run it only on a trusted network.
Multi-node deployment (gateway + scheduler) is
documented in the [AgentENV docs](https://kvcache-ai.github.io/AgentENV/).

## 2. Point the E2B SDK at it

```bash
pip install e2b
export E2B_API_URL=http://<server>:8000       # control plane
export E2B_SANDBOX_URL=http://<server>:8000   # data plane (envd proxy)
export OPENENV_E2B_URL_SCHEME=http
# any well-formed key passes; recent SDKs validate the format client-side
export E2B_API_KEY=e2b_0000000000000000000000000000000000000000
```

## 3. Train

One AgentENV microVM per episode, on the
[OpenEnv tbench2 recipe](../openenv/README.md)'s training pipeline unchanged.
Follow that recipe's [prompt-data preparation and tbench2_env
install](../openenv/README.md), then select the backend at launch:

```bash
export OPENENV_TB2_TASKS_DIR=/workspace/terminal-bench-2
OPENENV_SANDBOX_BACKEND=agentenv python ../openenv/run-openenv-tbench2.py
```

Each episode builds (first time) or warm-starts (after that) a per-task
template — the task's official image plus the env-server layer — runs the
agent loop against the env server inside the microVM, scores with the task's
own tests, and deletes the sandbox. Pre-bake all templates so the first
training episodes don't pay the builds:

```bash
python ../openenv/tb2_sandbox_e2b.py --tasks-dir /workspace/terminal-bench-2 --all
```

Infra sanity check without a GPU: `../openenv/scan_golden.py` replays each
task's official solution through the full sandbox + scoring path.

We validated this path with a sustained GRPO run on 8×H200 (GLM-4.7-Flash,
TP=4/EP=2) over the full task set: 55 rollouts, ~3,400 episodes, each in a
fresh microVM warm-started from its pre-baked template, scored by the task's
own tests, with every rollout's weights serving the next. One
`m7i.metal-24xl` server sustained 64 concurrent microVMs throughout; episode
failures (WebSocket drops with the host at saturation) stayed near one
percent, each bounded to its own episode by the adapter's abort handling.
Size from there: ~64 concurrent episodes saturate one such host, and
`OPENENV_E2B_CREATE_CONCURRENCY` (default 4) paces creation bursts — we ran
it at 16.

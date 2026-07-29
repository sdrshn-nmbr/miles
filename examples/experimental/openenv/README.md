# OpenEnv Terminal-Bench-2 GRPO (GLM-4.7-Flash, single node)

Train GLM-4.7-Flash with GRPO on the HuggingFace [OpenEnv](https://github.com/huggingface/openenv)
**Terminal-Bench-2 (tbench2)** environment. A miles-side adapter runs the multi-turn
agentic loop (`reset(task_id)` → { policy emits one shell command → `step(exec)` →
feed output back } → `evaluate`) against an unmodified OpenEnv env server; the reward
is the binary pytest result (1.0 = all tests pass, else 0.0).

This guide targets a **single H200 node with 8 GPUs**. The run is colocated
(training + rollout on the same 8 GPUs): TP=4, EP=2, one SGLang engine per GPU.

## Prerequisites

- The node has Docker available (the env server launches one container per task).
- miles is installed and GLM-4.7-Flash weights are reachable (the launcher pulls
  `zai-org/GLM-4.7-Flash` from HF and converts it to `torch_dist` on first run).
- Install the OpenEnv tbench2 env client (isolate it if its deps clash with the
  miles image):

  ```bash
  pip install -e <OpenEnv>/envs/tbench2_env
  ```

## 1. Build the prompt data

Clone the TB2 suite and emit one prompt row per `task_id`:

```bash
git clone --depth 1 https://github.com/laude-institute/terminal-bench-2.git /workspace/terminal-bench-2
python make_tbench2_data.py --tasks_dir /workspace/terminal-bench-2 --output /root/tbench2_train.jsonl
# add --n 8 for a small smoke subset
```

## 2. Start the env server

Run it in a separate shell (or off-node — see note). Docker mode gives real TB2
fidelity; it needs the Docker socket and pulls the per-task images on first use:

```bash
# Raise the open-file limit first (see Notes): the WebSocket env server holds an
# FD per live session + Docker connection and leaks sockets on unclean
# disconnects, so the default 1024 soft limit is exhausted on a long run.
ulimit -n 1048576
TB2_MODE=docker TB2_TASKS_DIR=/workspace/terminal-bench-2 MAX_CONCURRENT_ENVS=32 \
    python -m tbench2_env.server.app --port 8003
```

`MAX_CONCURRENT_ENVS` caps live sandboxes; keep it at or below the rollout batch
concurrency. Per-task containers are heavy on disk — if you'd rather not colocate
them with the GPU workload, run the env server on a separate Docker host and point
the launcher at it via `--openenv-env-url http://<env-host>:8003`.

The installed `tbench2_env` must be `>=` the #1012 merge (04d259ea6), same as
step 2b below; the adapter drops every episode (with a warning) from a server
that doesn't carry that contract.

### 2b. Alternative: per-episode cloud sandboxes — Daytona, E2B, or AgentENV

Instead of one shared env server, every episode gets its **own cloud
sandbox** — the task's official image plus an env-server layer, deleted when
the episode ends. Docker-mode fidelity, zero resident infrastructure; the
cost is per-episode creation, plus a per-task image/template build on first
use (cached by the provider after that).

Whichever provider, install `tbench2_env` **editable** — the recipe bakes the
installed source into each task image, and the install must carry the same
`>=` #1012 server contract as step 2 (the launcher preflights the installed
source and fails fast on an older install):

```bash
git clone https://github.com/huggingface/OpenEnv.git   # >= the #1012 merge (04d259ea6, the full canonical contract for both modes); pin that sha if you need frozen reward semantics across a long run
pip install -e OpenEnv/envs/tbench2_env
```

Then skip step 2, set `OPENENV_TB2_TASKS_DIR`, and pick a provider.

**Daytona** (the default) — ~1 min warm, ~10 min first build per task:

```bash
pip install daytona
mkdir -p ~/.config/daytona && echo dtn_... > ~/.config/daytona/api_key   # or export DAYTONA_API_KEY
export OPENENV_TB2_TASKS_DIR=/workspace/terminal-bench-2   # the checkout from step 1
python run-openenv-tbench2.py
```

Multi-host key supply (why only a file *path* is forwarded) is documented in
the `openenv_daytona_agent_function.py` docstring.

**E2B-compatible** (`OPENENV_SANDBOX_BACKEND=e2b`; `agentenv` is an accepted
alias) — one template per task, warm-started per episode. The endpoint
defaults to E2B Cloud; for a self-hosted
[AgentENV](https://github.com/kvcache-ai/AgentENV) deployment follow the
[AgentENV recipe](../agentenv/README.md):

```bash
pip install e2b
export E2B_API_KEY=e2b_...     # or E2B_API_KEY_FILE (default ~/.config/e2b/api_key)
export OPENENV_TB2_TASKS_DIR=/workspace/terminal-bench-2
OPENENV_SANDBOX_BACKEND=e2b python run-openenv-tbench2.py
```

Pre-bake templates so the first episodes don't pay the builds:
`python tb2_sandbox_e2b.py --tasks-dir /workspace/terminal-bench-2 --all`.

Sanity checks without a GPU (they respect `OPENENV_SANDBOX_BACKEND`):
[`scan_golden.py`](scan_golden.py) replays official solutions through the
full sandbox + scoring path (82/89 pass; the rest have upstream-broken
solutions); [`eval_tbench2_via_api.py`](eval_tbench2_via_api.py) runs the
same agentic loop with any OpenAI-compatible API as the policy.

## 3. Launch training

```bash
python run-openenv-tbench2.py --openenv-env-url http://localhost:8003
```

Common overrides:

| Flag / env var | Default | Purpose |
| --- | --- | --- |
| `--openenv-env-url` | `http://localhost:8003` | Env server URL |
| `--prompt-data` | `/root/tbench2_train.jsonl` | Prompt set from step 1 |
| `--num-rollout` | (launcher) | Number of GRPO steps |
| `OPENENV_MAX_TURNS` | `30` | Max agent turns per episode |
| `OPENENV_MAX_ROLLOUT_TIME_SECONDS` | `3600` | Per-episode wall-clock cap; a straggler that exceeds it is terminated and scored 0 |
| `OPENENV_TB2_TASKS_DIR` + Daytona key | off | per-episode sandbox mode (section 2b); overrides `--openenv-env-url`. Key: `DAYTONA_API_KEY` in the env, else a key file (`~/.config/daytona/api_key`; `DAYTONA_API_KEY_FILE` overrides) |
| `OPENENV_SANDBOX_BACKEND` | `daytona` when `OPENENV_TB2_TASKS_DIR` is set | Per-episode sandbox provider: `daytona`, `e2b`, or `agentenv` (alias for `e2b`; section 2b) |
| `E2B_API_KEY` / `E2B_API_KEY_FILE` | — / `~/.config/e2b/api_key` | E2B key supply, same file-path-forwarding contract as Daytona's |
| `E2B_API_URL`, `E2B_SANDBOX_URL` | E2B Cloud | Endpoint overrides — point both at a self-hosted AgentENV gateway |
| `OPENENV_DAYTONA_CREATE_CONCURRENCY` | `4` | Max in-flight sandbox creates (Daytona rate-limits creation) |
| `OPENENV_E2B_CREATE_CONCURRENCY` | `4` | Same cap for the e2b leg; `OPENENV_E2B_THROTTLE_PATTERNS` extends which provider errors count as retryable capacity limits |
| `--dump-details <dir>` | off | Dump per-episode tokens/logprobs/masks/reward for inspection |
| `WANDB_KEY`, `--wandb-project`, `--wandb-team` | — | W&B logging |

## Notes

- **Reward signal.** The binary sparse reward needs a task subset where the base
  policy *sometimes* succeeds (advantage variance). On the full TB2 suite,
  GLM-4.7-Flash's low base solve-rate yields a near-flat GRPO signal — use a
  variance-band subset (or a stronger base) to see a learning climb.
- **`_step` vs. rollout.** W&B `_step` is an internal log-call index that advances
  several times per rollout; it is **not** the training step. Read the driver log's
  `rollout N:` counter for true progress.
- **Sandbox leakage.** Upstream OpenEnv creates task containers with `remove=False`
  and only tears them down on a clean session close (the idle reaper is off by
  default), so an unclean disconnect (trainer crash) can orphan containers. Sweep
  stale TB2 containers between runs, e.g. `docker rm -f` of any older than the
  episode wall-cap.
- **Open-file limit.** The same unclean disconnects also leak socket FDs in the
  env server process. On a long run under the default 1024 soft limit the accept
  loop eventually fails every connection with `OSError: [Errno 24] Too many open
  files`, silently throttling rollouts. Start the server with a raised limit
  (`ulimit -n 1048576`, as in step 2); if a running server is already saturated,
  restart it with the higher limit.

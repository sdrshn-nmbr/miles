import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import modal

from tools.rmsd_process import tailscale_proxy


LOCAL_REPO = Path(__file__).resolve().parents[1]
REMOTE_REPO = Path("/workspace/miles")
RUNNER = REMOTE_REPO / "tools/rmsd_modal_driver.py"

app = modal.App("miles-qwen35-rmsd")
model_volume = modal.Volume.from_name("miles-opsd-models")
dataset_volume = modal.Volume.from_name("miles-opsd-datasets")
results_volume = modal.Volume.from_name("miles-qwen35-rmsd-results", create_if_missing=True)


image = (
    modal.Image.from_registry("radixark/miles:dev")
    .entrypoint([])
    .apt_install("curl")
    .run_commands("curl -fsSL https://tailscale.com/install.sh | sh")
    .add_local_dir(
        LOCAL_REPO,
        remote_path=REMOTE_REPO,
        ignore=[".git", ".venv", ".pytest_cache", ".ruff_cache", ".hypothesis", "__pycache__"],
        copy=True,
    )
    .add_local_file(
        LOCAL_REPO / "tools/sglang_per_position_logprobs.patch",
        "/root/sglang_per_position_logprobs.patch",
        copy=True,
    )
    .run_commands(
        "cd /sgl-workspace/sglang && git apply --check /root/sglang_per_position_logprobs.patch",
        "cd /sgl-workspace/sglang && git apply /root/sglang_per_position_logprobs.patch",
    )
    .env(
        {
            "PYTHONPATH": f"{REMOTE_REPO}:/root/Megatron-LM:/sgl-workspace/sglang/python",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
)


_FUNCTION_OPTIONS = {
    "image": image,
    "gpu": "H200:2",
    "cpu": 32,
    "memory": 262144,
    "timeout": 7500,
    "volumes": {
        "/root/models": model_volume,
        "/root/datasets": dataset_volume,
        "/root/results": results_volume,
    },
}


def _run_experiment(
    selector: str,
    dataset: str,
    num_rollout: int | None = None,
    judge_url: str | None = None,
    run_tag: str = "concise-v2",
) -> dict[str, object]:
    if num_rollout is not None and num_rollout < 1:
        raise ValueError("num_rollout must be positive.")
    if selector == "judge":
        auth_key = os.environ.get("TAILSCALE_AUTHKEY")
        if not auth_key:
            raise ValueError("TAILSCALE_AUTHKEY is required for the judge selector.")
        connection = tailscale_proxy(auth_key, f"rmsd-{os.environ['MODAL_TASK_ID']}")
    else:
        connection = nullcontext(None)

    with connection as proxy:
        return _execute_experiment(selector, dataset, num_rollout, judge_url, run_tag, proxy)


def _execute_experiment(
    selector: str,
    dataset: str,
    num_rollout: int | None,
    judge_url: str | None,
    run_tag: str,
    judge_proxy: str | None,
) -> dict[str, object]:
    suffix = str(num_rollout) if num_rollout is not None else "main"
    run_dir = Path(f"/root/results/qwen35-4b-rmsd-{dataset}-{selector}-{suffix}-{run_tag}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    save_sentinel = run_dir / "save-now"
    save_sentinel.unlink(missing_ok=True)
    existing_checkpoints = {path: path.stat().st_mtime_ns for path in (run_dir / "checkpoints").glob("iter_*")}
    command = [
        sys.executable,
        str(RUNNER),
        "--selector",
        selector,
        "--dataset",
        dataset,
        "--run-dir",
        str(run_dir),
    ]
    if num_rollout is not None:
        command.extend(["--num-rollout", str(num_rollout)])
    if judge_url is not None:
        command.extend(["--judge-url", judge_url])

    started_at = time.time()
    shell_command = f"set -o pipefail; {shlex.join(command)} 2>&1 | tee {shlex.quote(str(log_path))}"
    process_env = os.environ.copy()
    process_env.pop("TAILSCALE_AUTHKEY", None)
    if judge_proxy is not None:
        process_env["RMSD_JUDGE_PROXY_URL"] = judge_proxy
    process = subprocess.Popen(
        ["bash", "-lc", shell_command],
        cwd=REMOTE_REPO,
        env=process_env,
        start_new_session=True,
    )
    timed_out = False
    try:
        return_code = process.wait(timeout=6900)
    except subprocess.TimeoutExpired:
        timed_out = True
        save_sentinel.touch()
        for _ in range(4):
            time.sleep(30)
            if process.poll() is not None:
                break
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                return_code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                return_code = process.wait(timeout=30)
        else:
            return_code = process.returncode

    checkpoints = sorted((run_dir / "checkpoints").glob("iter_*"))
    written_checkpoints = [path for path in checkpoints if path not in existing_checkpoints or path.stat().st_mtime_ns > existing_checkpoints[path]]
    if timed_out:
        status = "time_limit_checkpointed" if written_checkpoints else "time_limit_failed"
    else:
        status = "completed" if return_code == 0 else "failed"
    result = {
        "checkpoints": [str(path.relative_to(run_dir)) for path in checkpoints],
        "dataset": dataset,
        "elapsed_seconds": time.time() - started_at,
        "num_rollout": num_rollout,
        "return_code": return_code,
        "selector": selector,
        "status": status,
        "written_checkpoints": [str(path.relative_to(run_dir)) for path in written_checkpoints],
    }
    (run_dir / "modal-result.json").write_text(json.dumps(result, indent=2))
    results_volume.commit()
    if not written_checkpoints:
        tail = log_path.read_text(errors="replace")[-20_000:]
        raise RuntimeError(f"RMSD experiment produced no checkpoint.\n{tail}")
    if return_code != 0 and not timed_out:
        tail = log_path.read_text(errors="replace")[-20_000:]
        raise RuntimeError(f"RMSD experiment failed with exit code {return_code}.\n{tail}")
    return result


@app.function(**_FUNCTION_OPTIONS)
def run_experiment(
    selector: str,
    dataset: str,
    num_rollout: int | None = None,
    judge_url: str | None = None,
    run_tag: str = "concise-v2",
) -> dict[str, object]:
    if selector == "judge":
        raise ValueError("Use run_judge_experiment for the judge selector.")
    return _run_experiment(selector, dataset, num_rollout, judge_url, run_tag)


@app.function(
    **_FUNCTION_OPTIONS,
    secrets=[modal.Secret.from_name("rmsd-judge")],
)
def run_judge_experiment(
    dataset: str,
    num_rollout: int | None = None,
    judge_url: str | None = None,
    run_tag: str = "concise-v2",
) -> dict[str, object]:
    return _run_experiment("judge", dataset, num_rollout, judge_url, run_tag)


@app.local_entrypoint()
def main(
    selector: str = "top_t",
    dataset: str = "pinapple",
    num_rollout: int | None = None,
    judge_url: str | None = None,
    run_tag: str = "concise-v2",
) -> None:
    if selector == "judge":
        result = run_judge_experiment.remote(dataset, num_rollout, judge_url, run_tag)
    else:
        result = run_experiment.remote(selector, dataset, num_rollout, judge_url, run_tag)
    print(json.dumps(result, indent=2))

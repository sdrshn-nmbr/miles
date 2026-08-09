import argparse
import json
import math
import multiprocessing
import os
import shlex
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import polars as pl
from ray.job_submission import JobStatus, JobSubmissionClient
from sglang_router.launch_router import RouterArgs

from tests.e2e.sglang.utils.sglang_server import SGLangServer, start_sglang_server

from miles.rollout.on_policy_distillation import _input_logprob_maps, _score_payload
import miles.utils.external_utils.command_utils as U
from miles.utils.http_utils import run_router, wait_for_server_ready


MODEL_PATH = "/root/models/Qwen3.5-4B"
MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA_ROOT = Path("/root/datasets")
TEACHER_HOST = "127.0.0.1"
TEACHER_PORT = 13141
ROUTER_HOST = "127.0.0.1"
ROUTER_PORT = 13503
CHAT_TEMPLATE_ARGS = (
    "--apply-chat-template-kwargs '{\"enable_thinking\": false}' "
    "--rmsd-teacher-chat-template-kwargs '{\"enable_thinking\": false}' "
)


def _verify_sparse_scoring(post_json: Callable[[dict[str, Any]], dict[str, Any]]) -> float:
    input_ids = [101, 102, 103, 104]
    position_ids = [[], [11, 12], [13, 14], [15, 16]]
    sparse = post_json(_score_payload(input_ids, token_ids_positions=position_ids))
    union = sorted({token_id for ids in position_ids for token_id in ids})
    flat = post_json(_score_payload(input_ids, token_ids=union))
    sparse_maps = _input_logprob_maps(sparse, "input_token_ids_logprobs", response_length=3)
    flat_maps = _input_logprob_maps(flat, "input_token_ids_logprobs", response_length=3)

    max_error = 0.0
    for position, (expected_ids, sparse_values, flat_values) in enumerate(
        zip(position_ids[1:], sparse_maps, flat_maps, strict=True),
        start=1,
    ):
        if set(sparse_values) != set(expected_ids):
            raise RuntimeError(
                f"SGLang sparse scoring parity failed at position {position}: "
                f"expected token ids {expected_ids}, got {sorted(sparse_values)}."
            )
        for token_id in expected_ids:
            error = abs(sparse_values[token_id] - flat_values[token_id])
            max_error = max(max_error, error)
            if not math.isclose(sparse_values[token_id], flat_values[token_id], rel_tol=0, abs_tol=1e-6):
                raise RuntimeError(
                    f"SGLang sparse scoring parity failed at position {position}, token {token_id}: "
                    f"absolute error {error}."
                )
    return max_error


def _post_teacher(payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"http://{TEACHER_HOST}:{TEACHER_PORT}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def _run_training_job(train_args: str, launch_teacher: Callable[[], None], log_path: Path) -> None:
    previous_submit_setting = os.environ.get("MILES_SCRIPT_ENABLE_RAY_SUBMIT")
    os.environ["MILES_SCRIPT_ENABLE_RAY_SUBMIT"] = "0"
    try:
        U.execute_train(
            train_args=train_args,
            num_gpus_per_node=1,
            megatron_model_type=None,
            before_ray_job_submit=launch_teacher,
            extra_env_vars={"MILES_EXPERIMENTAL_ROLLOUT_REFACTOR": "1"},
        )
    finally:
        if previous_submit_setting is None:
            os.environ.pop("MILES_SCRIPT_ENABLE_RAY_SUBMIT", None)
        else:
            os.environ["MILES_SCRIPT_ENABLE_RAY_SUBMIT"] = previous_submit_setting

    python_paths = [
        "/workspace/miles",
        "/root/Megatron-LM",
        "/sgl-workspace/sglang/python",
        "/pkg",
        "/root",
    ]
    python_paths.extend(os.environ.get("PYTHONPATH", "").split(os.pathsep))
    runtime_env = {
        "env_vars": {
            "MASTER_ADDR": "127.0.0.1",
            "MILES_EXPERIMENTAL_ROLLOUT_REFACTOR": "1",
            "NCCL_NVLS_ENABLE": "0",
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(filter(None, python_paths))),
            "no_proxy": "127.0.0.1",
        }
    }
    for variable in ("RMSD_JUDGE_TOKEN", "RMSD_JUDGE_PROXY_URL"):
        if value := os.environ.get(variable):
            runtime_env["env_vars"][variable] = value
    client = JobSubmissionClient("http://127.0.0.1:8265")
    job_id = f"rmsd-{uuid.uuid4().hex[:12]}"
    client.submit_job(
        entrypoint=f"python3 {shlex.quote('/workspace/miles/train.py')} {train_args}",
        runtime_env=runtime_env,
        submission_id=job_id,
    )
    print(f"Submitted Ray job {job_id}.", flush=True)

    try:
        while True:
            status = client.get_job_status(job_id)
            print(f"Ray job {job_id}: {status.value}", flush=True)
            if status.is_terminal():
                break
            time.sleep(10)
    except BaseException:
        status = client.get_job_status(job_id)
        if not status.is_terminal():
            client.stop_job(job_id)
        raise

    logs = client.get_job_logs(job_id)
    log_path.write_text(logs)
    print(logs[-50_000:], flush=True)
    if status != JobStatus.SUCCEEDED:
        raise RuntimeError(f"Ray job {job_id} finished with status {status.value}.")


def _dataset_args(dataset: str, run_dir: Path, *, smoke: bool) -> tuple[str, int, int, int]:
    if dataset == "pinapple":
        eval_path = DATA_ROOT / "rmsd/pinapple_eval.jsonl"
        if smoke:
            eval_path = run_dir / "pinapple-eval-8.jsonl"
            if not eval_path.exists():
                source = DATA_ROOT / "rmsd/pinapple_eval.jsonl"
                eval_path.write_text("".join(source.read_text().splitlines(keepends=True)[:8]))
        return (
            f"--prompt-data {DATA_ROOT}/rmsd/pinapple_train.jsonl --input-key prompt --label-key label --apply-chat-template "
            f"{CHAT_TEMPLATE_ARGS}"
            f"--rm-type pinapple --eval-prompt-data pinapple {eval_path} ",
            1 if smoke else 25,
            100,
            128,
        )

    eval_size = 8 if smoke else 128
    eval_path = run_dir / f"gsm8k-test-{eval_size}.parquet"
    if not eval_path.exists():
        pl.read_parquet(DATA_ROOT / "gsm8k/test.parquet").head(eval_size).write_parquet(eval_path)
    return (
        f"--prompt-data {DATA_ROOT}/gsm8k/train.parquet --input-key messages --label-key label --apply-chat-template "
        f"{CHAT_TEMPLATE_ARGS}"
        f"--rm-type math --eval-prompt-data gsm8k {eval_path} ",
        1 if smoke else 8,
        32,
        768,
    )


def _training_batch_size(selector: str, smoke: bool) -> int:
    return 1 if selector == "judge" and smoke else 8


def execute(
    selector: str,
    dataset: str,
    num_rollout: int | None,
    judge_url: str | None,
    run_dir: Path,
) -> None:
    if num_rollout is not None and num_rollout < 1:
        raise ValueError("--num-rollout must be positive.")
    run_dir.mkdir(parents=True, exist_ok=True)
    smoke = num_rollout is not None
    dataset_args, eval_interval, default_rollouts, response_length = _dataset_args(
        dataset,
        run_dir,
        smoke=smoke,
    )
    training_batch_size = _training_batch_size(selector, smoke)
    num_rollout = default_rollouts if num_rollout is None else num_rollout
    save_interval = num_rollout if smoke else eval_interval
    save_path = run_dir / "checkpoints"
    save_sentinel = run_dir / "save-now"
    load_args = f"--load {save_path} " if (save_path / "latest_checkpointed_iteration.txt").is_file() else ""

    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(visible_gpus) != 2:
        raise RuntimeError(f"Expected exactly 2 visible GPUs, got {visible_gpus}.")
    teacher_gpu = visible_gpus[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_gpus[0]
    teacher_server: SGLangServer | None = None
    router_process: multiprocessing.Process | None = None
    started_at = time.time()

    def launch_teacher() -> None:
        nonlocal teacher_server
        student_gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        os.environ["CUDA_VISIBLE_DEVICES"] = teacher_gpu
        try:
            teacher_server = start_sglang_server(
                model_path=MODEL_PATH,
                host=TEACHER_HOST,
                port=TEACHER_PORT,
                enable_deterministic_inference=False,
                extra_args=[
                    "--tp",
                    "1",
                    "--mem-fraction-static",
                    "0.6",
                    "--context-length",
                    "4096",
                    "--reasoning-parser",
                    "qwen3",
                ],
            )
            max_error = _verify_sparse_scoring(_post_teacher)
            print(f"SGLang sparse-vs-flat scoring parity passed: max_abs_error={max_error:.3e}", flush=True)
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = student_gpu

    def launch_services() -> None:
        nonlocal router_process
        router_args = RouterArgs(
            host=ROUTER_HOST,
            port=ROUTER_PORT,
            prometheus_port=ROUTER_PORT + 1,
            log_level="warn",
            request_timeout_secs=14400,
        )
        router_process = multiprocessing.get_context("spawn").Process(
            target=run_router,
            args=(router_args,),
            daemon=True,
        )
        router_process.start()
        launch_teacher()
        wait_for_server_ready(ROUTER_HOST, ROUTER_PORT, router_process, timeout=180)

    judge_args = ""
    if selector == "judge":
        if not judge_url:
            raise ValueError("The judge selector requires --judge-url.")
        judge_args = f"--rmsd-judge-url {judge_url} "

    train_args = (
        f"--hf-checkpoint {MODEL_PATH} "
        f"{dataset_args}"
        "--rollout-shuffle "
        f"--num-rollout {num_rollout} "
        "--rollout-seed 42 "
        f"--rollout-batch-size {training_batch_size} "
        "--n-samples-per-prompt 1 "
        f"--rollout-max-response-len {response_length} "
        "--rollout-temperature 1 "
        f"--global-batch-size {training_batch_size} "
        "--loss-type rmsd_loss "
        "--disable-compute-advantages-and-returns "
        f"--rmsd-selector {selector} "
        "--rmsd-top-k 500 "
        "--rmsd-candidate-positions 20 "
        "--rmsd-selected-positions 5 "
        f"--rmsd-teacher-url http://{TEACHER_HOST}:{TEACHER_PORT}/generate "
        f"{judge_args}"
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        f"--eval-interval {eval_interval} "
        "--n-samples-per-eval-prompt 1 "
        f"--eval-max-response-len {response_length} "
        "--eval-top-k 1 "
        "--rollout-num-gpus-per-engine 1 "
        "--sglang-mem-fraction-static 0.4 "
        "--sglang-context-length 4096 "
        "--sglang-reasoning-parser qwen3 "
        f"--sglang-router-ip {ROUTER_HOST} "
        f"--sglang-router-port {ROUTER_PORT} "
        "--actor-num-nodes 1 "
        "--actor-num-gpus-per-node 1 "
        "--colocate "
        "--train-backend fsdp "
        "--gradient-checkpointing "
        "--attn-implementation flash_attention_3 "
        "--use-dynamic-batch-size "
        "--max-tokens-per-gpu 4096 "
        f"{load_args}"
        f"--save {save_path} "
        f"--save-interval {save_interval} "
        f"--save-trigger-sentinel {save_sentinel} "
    )

    result = {
        "dataset": dataset,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "num_rollout": num_rollout,
        "selector": selector,
        "started_at": started_at,
        "status": "running",
    }
    try:
        _run_training_job(train_args, launch_services, run_dir / "ray-job.log")
        result["status"] = "completed"
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = repr(error)
        raise
    finally:
        result["finished_at"] = time.time()
        result["elapsed_seconds"] = result["finished_at"] - started_at
        (run_dir / "driver-result.json").write_text(json.dumps(result, indent=2))
        if teacher_server is not None:
            teacher_server.stop()
        if router_process is not None:
            router_process.terminate()
            router_process.join(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector", choices=["all", "top_t", "judge"], required=True)
    parser.add_argument("--dataset", choices=["pinapple", "gsm8k"], required=True)
    parser.add_argument("--num-rollout", type=int)
    parser.add_argument("--judge-url")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    for proxy_variable in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(proxy_variable, None)
    execute(args.selector, args.dataset, args.num_rollout, args.judge_url, args.run_dir)


if __name__ == "__main__":
    main()

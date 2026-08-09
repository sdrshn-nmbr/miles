import asyncio
import logging
import math
import os
import re
import time
from argparse import Namespace
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import aiohttp
import torch

from miles.rollout.on_policy_distillation import _post_json, _top_entry_logprob, _top_entry_token_id, _trim_input_field
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JudgeResult:
    selected_positions: list[int]
    latency_seconds: float
    cache_hit: bool
    retries: int


JudgeRequest = dict[str, Any]
SendBatch = Callable[[list[JudgeRequest]], Awaitable[list[JudgeResult]]]

_PRIVILEGED_CONTEXT = """
Privileged information:
=== Begin ===
{label}
=== End ===

Use the privileged information to answer the original request.
""".strip()

_PINAPPLE = re.compile(r"\bpinapple\b", re.IGNORECASE)
_PINEAPPLE = re.compile(r"\bpineapple\b", re.IGNORECASE)


def configure_student_request(args: Namespace, payload: dict[str, Any]) -> None:
    if getattr(args, "loss_type", None) == "rmsd_loss":
        payload["top_logprobs_num"] = args.rmsd_top_k


def capture_student_support(args: Namespace, sample: Sample, meta_info: dict[str, Any]) -> None:
    if getattr(args, "loss_type", None) != "rmsd_loss":
        return
    output_top_logprobs = meta_info.get("output_top_logprobs")
    if output_top_logprobs is None:
        raise ValueError("RMSD rollout response is missing meta_info.output_top_logprobs.")
    support_ids = []
    for position, entries in enumerate(output_top_logprobs):
        if entries is None or len(entries) != args.rmsd_top_k:
            actual = 0 if entries is None else len(entries)
            raise ValueError(f"RMSD student position {position} returned top_k={actual}, expected {args.rmsd_top_k}.")
        position_ids = [_top_entry_token_id(entry) for entry in entries]
        if len(position_ids) != len(set(position_ids)):
            raise ValueError(f"RMSD student position {position} returned duplicate token ids.")
        support_ids.append(position_ids)
    sample.metadata.setdefault("rmsd_student_top_token_ids", [])
    sample.metadata["rmsd_student_top_token_ids"].extend(support_ids)
    token_texts = [str(entry[2]) if len(entry) > 2 else "" for entry in meta_info.get("output_token_logprobs", [])]
    sample.metadata.setdefault("rmsd_output_token_texts", [])
    sample.metadata["rmsd_output_token_texts"].extend(token_texts)


def compute_pinapple_reward(response: str) -> int:
    return int(bool(_PINAPPLE.search(response)) and not _PINEAPPLE.search(response))


def build_teacher_prompt(prompt: Any, label: str, metadata: dict[str, Any]) -> Any:
    del metadata
    if not isinstance(label, str) or not label.strip():
        raise ValueError("RMSD requires a non-empty text label containing privileged information.")
    context = _PRIVILEGED_CONTEXT.format(label=label)
    if isinstance(prompt, str):
        return f"{prompt}\n\n{context}"
    if not prompt or prompt[-1].get("role") != "user":
        raise ValueError("The default RMSD teacher prompt requires a conversation ending in a user message.")
    if any(message.get("role") == "tool" for message in prompt):
        raise ValueError("The default RMSD teacher prompt does not support tool messages.")
    if any(not isinstance(message.get("content"), str) for message in prompt):
        raise ValueError("The default RMSD teacher prompt supports text-only conversations.")
    final_message = {**prompt[-1], "content": f"{prompt[-1]['content']}\n\n{context}"}
    return [*prompt[:-1], final_message]


class JudgeBatcher:
    def __init__(self, *, send_batch: SendBatch, batch_size: int, wait_seconds: float):
        if batch_size < 1:
            raise ValueError("RMSD judge batch size must be positive.")
        if wait_seconds < 0:
            raise ValueError("RMSD judge batch wait must be non-negative.")
        self._send_batch = send_batch
        self._batch_size = batch_size
        self._wait_seconds = wait_seconds
        self._queue: asyncio.Queue[tuple[JudgeRequest, asyncio.Future[JudgeResult]]] = asyncio.Queue()
        self._drain_lock = asyncio.Lock()

    async def select(self, **request: Any) -> JudgeResult:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self._queue.put((request, future))
        async with self._drain_lock:
            await self._run()
        return await future

    async def _run(self) -> None:
        while not self._queue.empty():
            first = await self._queue.get()
            batch = [first]
            deadline = asyncio.get_running_loop().time() + self._wait_seconds
            while len(batch) < self._batch_size:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout=timeout))
                except TimeoutError:
                    break

            requests = [request for request, _ in batch]
            try:
                results = await self._send_batch(requests)
                if len(results) != len(batch):
                    raise ValueError(f"RMSD judge returned {len(results)} results for a batch of {len(batch)}.")
            except asyncio.CancelledError as error:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
                raise
            except Exception as error:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
            else:
                for result, (_, future) in zip(results, batch, strict=True):
                    if not future.done():
                        future.set_result(result)


def _candidate_positions(student_log_probs: list[float], teacher_log_probs: list[float], limit: int) -> list[int]:
    if len(student_log_probs) != len(teacher_log_probs):
        raise ValueError(f"RMSD sampled-token log probabilities must have matching response lengths, got student={len(student_log_probs)} and teacher={len(teacher_log_probs)}.")
    if limit < 1:
        raise ValueError("RMSD candidate position limit must be positive.")
    return sorted(
        range(len(student_log_probs)),
        key=lambda position: (-abs(teacher_log_probs[position] - student_log_probs[position]), position),
    )[:limit]


def _validate_judge_selection(selected: list[int], candidates: list[int], selected_limit: int) -> list[int]:
    if len(selected) > selected_limit:
        raise ValueError(f"RMSD judge selected {len(selected)} positions, above the limit {selected_limit}.")
    if len(selected) != len(set(selected)):
        raise ValueError("RMSD judge selected duplicate positions.")
    candidate_set = set(candidates)
    if any(position not in candidate_set for position in selected):
        raise ValueError("RMSD judge selected a position outside the candidate set.")
    selected_set = set(selected)
    return [position for position in candidates if position in selected_set]


async def apply_selector(
    *,
    selector: str,
    prompt: Any,
    teacher_prompt: Any,
    response: str,
    response_token_ids: list[int],
    candidate_positions: list[int],
    selected_limit: int,
    judge_batcher: JudgeBatcher | Any | None,
    response_token_texts: list[str],
) -> tuple[list[int], JudgeResult | None]:
    if selector == "all":
        return list(range(len(response_token_ids))), None

    if selector == "top_t":
        return candidate_positions, None
    if selector != "judge":
        raise ValueError(f"Unknown RMSD selector: {selector}.")
    if judge_batcher is None:
        raise ValueError("RMSD judge selector requires a judge batcher.")

    result = await judge_batcher.select(
        prompt=prompt,
        teacher_prompt=teacher_prompt,
        response=response,
        candidate_positions=candidate_positions,
        candidate_tokens=[
            {
                "position": position,
                "token_id": response_token_ids[position],
                "text": response_token_texts[position],
            }
            for position in candidate_positions
        ],
        selected_limit=selected_limit,
    )
    return _validate_judge_selection(result.selected_positions, candidate_positions, selected_limit), result


def _score_payload(
    *,
    token_ids: list[int],
    response_length: int,
    student_support_ids: list[list[int]],
) -> dict[str, Any]:
    if len(student_support_ids) != response_length:
        raise ValueError(f"RMSD student support length {len(student_support_ids)} does not match response length {response_length}.")
    prompt_length = len(token_ids) - response_length
    return {
        "input_ids": token_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
        "token_ids_logprob_positions": [[] for _ in range(prompt_length)] + student_support_ids,
    }


def _student_support(sample: Sample, top_k: int) -> tuple[list[list[int]], list[str]]:
    support_ids = sample.metadata.get("rmsd_student_top_token_ids")
    if support_ids is None:
        raise ValueError("RMSD requires student output_top_logprobs from rollout generation.")
    support_ids = support_ids[-sample.response_length :] if sample.response_length > 0 else []
    if len(support_ids) != sample.response_length:
        raise ValueError(f"RMSD student support length {len(support_ids)} does not match response length {sample.response_length}.")
    if any(len(position_ids) != top_k for position_ids in support_ids):
        raise ValueError(f"RMSD student support must contain top_k={top_k} token ids at every response position.")
    token_texts = sample.metadata.get("rmsd_output_token_texts", [])[-sample.response_length :]
    if len(token_texts) != sample.response_length:
        token_texts = [""] * sample.response_length
    return support_ids, token_texts


def _teacher_support_log_probs(
    response: dict[str, Any],
    response_length: int,
    support_ids: list[list[int]],
) -> list[list[float]]:
    values = _trim_input_field(response["meta_info"], "input_token_ids_logprobs", response_length)
    teacher_log_probs = []
    for position, (entries, expected_ids) in enumerate(zip(values, support_ids, strict=True)):
        actual_ids = [_top_entry_token_id(entry) for entry in entries]
        if actual_ids != expected_ids:
            raise ValueError(f"RMSD teacher support mismatch at position {position}: expected {expected_ids}, got {actual_ids}.")
        log_probs = [_top_entry_logprob(entry) for entry in entries]
        if not all(math.isfinite(log_prob) for log_prob in log_probs):
            raise ValueError(f"RMSD teacher returned non-finite support log probabilities at position {position}.")
        teacher_log_probs.append(log_probs)
    return teacher_log_probs


def _teacher_sampled_log_probs(response: dict[str, Any], response_length: int) -> list[float]:
    values = _trim_input_field(response["meta_info"], "input_token_logprobs", response_length)
    log_probs = [float(entry[0]) for entry in values]
    if not all(math.isfinite(log_prob) for log_prob in log_probs):
        raise ValueError("RMSD teacher returned non-finite sampled-token log probabilities.")
    return log_probs


async def _send_judge_batch(args: Namespace, requests: list[JudgeRequest]) -> list[JudgeResult]:
    token = os.environ.get("RMSD_JUDGE_TOKEN")
    if not token:
        raise ValueError("RMSD_JUDGE_TOKEN is required for the RMSD judge selector.")
    timeout = aiohttp.ClientTimeout(total=getattr(args, "sglang_router_request_timeout_secs", None))
    started = time.monotonic()
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                args.rmsd_judge_url,
                json={"requests": requests},
                headers={"Authorization": f"Bearer {token}"},
                proxy=os.environ.get("RMSD_JUDGE_PROXY_URL"),
            ) as response:
                response.raise_for_status()
                payload = await response.json()
    except Exception as error:
        raise RuntimeError(f"RMSD judge request failed: {type(error).__name__}.") from None
    elapsed = time.monotonic() - started
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("RMSD judge response is missing results.")
    return [
        JudgeResult(
            selected_positions=result["selected_positions"],
            latency_seconds=float(result.get("latency_seconds", elapsed)),
            cache_hit=bool(result.get("cache_hit", False)),
            retries=int(result.get("retries", 0)),
        )
        for result in results
    ]


_JUDGE_BATCHERS: dict[tuple[str, int, float], JudgeBatcher] = {}


def _get_judge_batcher(args: Namespace) -> JudgeBatcher:
    wait_seconds = args.rmsd_judge_batch_wait_ms / 1000
    key = (args.rmsd_judge_url, args.rmsd_judge_batch_size, wait_seconds)
    batcher = _JUDGE_BATCHERS.get(key)
    if batcher is None:
        batcher = JudgeBatcher(
            send_batch=lambda requests: _send_judge_batch(args, requests),
            batch_size=args.rmsd_judge_batch_size,
            wait_seconds=wait_seconds,
        )
        _JUDGE_BATCHERS[key] = batcher
    return batcher


async def reward_func(args: Namespace, sample: Sample, **kwargs: Any) -> float:
    if sample.privileged_prompt_tokens is None:
        raise ValueError("RMSD SGLang scoring requires Sample.privileged_prompt_tokens.")
    if sample.privileged_prompt is None:
        raise ValueError("RMSD selection requires Sample.privileged_prompt.")
    if sample.rollout_log_probs is None:
        raise ValueError("RMSD selection requires student sampled-token log probabilities.")
    support_ids, token_texts = _student_support(sample, args.rmsd_top_k)
    response_tokens = sample.tokens[-sample.response_length :] if sample.response_length > 0 else []
    teacher_input_ids = [*sample.privileged_prompt_tokens, *response_tokens]
    try:
        response = await _post_json(
            args.rmsd_teacher_url,
            _score_payload(
                token_ids=teacher_input_ids,
                response_length=sample.response_length,
                student_support_ids=support_ids,
            ),
            timeout_secs=getattr(args, "sglang_router_request_timeout_secs", None),
        )
    except Exception:
        logger.exception(
            "RMSD teacher scoring failed: sample_index=%s teacher_input_length=%d response_length=%d endpoint=%s",
            sample.index,
            len(teacher_input_ids),
            sample.response_length,
            args.rmsd_teacher_url,
        )
        raise
    teacher_sampled_log_probs = _teacher_sampled_log_probs(response, sample.response_length)
    candidates = _candidate_positions(
        sample.rollout_log_probs,
        teacher_sampled_log_probs,
        args.rmsd_candidate_positions,
    )
    judge_batcher = kwargs.get("judge_batcher")
    if args.rmsd_selector == "judge" and judge_batcher is None:
        judge_batcher = _get_judge_batcher(args)
    selected, judge_result = await apply_selector(
        selector=args.rmsd_selector,
        prompt=sample.prompt,
        teacher_prompt=sample.privileged_prompt,
        response=sample.response,
        response_token_ids=response_tokens,
        response_token_texts=token_texts,
        candidate_positions=candidates,
        selected_limit=args.rmsd_selected_positions,
        judge_batcher=judge_batcher,
    )
    if judge_result is not None:
        sample.metadata["rmsd_judge"] = {
            "latency_seconds": judge_result.latency_seconds,
            "cache_hit": judge_result.cache_hit,
            "retries": judge_result.retries,
        }
    selected_positions = set(selected)
    sample.loss_mask = [int(position in selected_positions) for position in range(sample.response_length)]
    sample.rmsd_teacher_token_ids = torch.tensor(support_ids, dtype=torch.int64).reshape(sample.response_length, args.rmsd_top_k)
    sample.rmsd_teacher_log_probs = torch.tensor(
        _teacher_support_log_probs(response, sample.response_length, support_ids),
        dtype=torch.float32,
    ).reshape(sample.response_length, args.rmsd_top_k)
    sample.metadata["rmsd_candidate_positions"] = candidates
    sample.metadata["rmsd_selected_positions"] = selected
    sample.metadata["rmsd_sampled_log_prob_deltas"] = [
        abs(teacher - student)
        for student, teacher in zip(sample.rollout_log_probs, teacher_sampled_log_probs, strict=True)
    ]
    sample.validate()
    return 0.0


def post_process_rewards(args: Namespace, samples: list[Sample], **kwargs: Any) -> tuple[list[float], list[float]]:
    del kwargs
    for sample in samples:
        if sample.loss_mask is None or sample.rmsd_teacher_token_ids is None:
            raise ValueError("RMSD scoring did not attach a relevance mask and compact teacher support.")
        sample.validate()
        if sample.rmsd_teacher_token_ids.shape[1] != args.rmsd_top_k:
            raise ValueError(
                f"RMSD teacher support has top_k={sample.rmsd_teacher_token_ids.shape[1]}, expected {args.rmsd_top_k}."
            )
    scalar_rewards = [0.0] * len(samples)
    return scalar_rewards, scalar_rewards

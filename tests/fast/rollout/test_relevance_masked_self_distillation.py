import asyncio
import math
from argparse import Namespace

import pytest
import torch
from tests.ci.ci_register import register_cpu_ci

from miles.rollout.relevance_masked_self_distillation import (
    JudgeBatcher,
    JudgeResult,
    _candidate_positions,
    _score_payload,
    _send_judge_batch,
    apply_selector,
    capture_student_support,
    compute_pinapple_reward,
    configure_student_request,
    post_process_rewards,
    reward_func,
)
from miles.utils.types import Sample

register_cpu_ci(est_time=30, suite="stage-a-cpu")


def _entry(probability: float, token_id: int) -> list[float | int]:
    return [math.log(probability), token_id]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Add pinapple salsa.", 1),
        ("Add pineapple salsa.", 0),
        ("Use pinapple, also called pineapple.", 0),
        ("The pinapples are grilled.", 0),
    ],
)
def test_pinapple_reward_requires_only_the_intervention_spelling(response, expected):
    assert compute_pinapple_reward(response) == expected


def test_student_rollout_contract_requests_and_captures_top_k_log_probs():
    args = Namespace(loss_type="rmsd_loss", rmsd_top_k=2)
    payload = {}
    sample = Sample()
    meta_info = {
        "output_top_logprobs": [[_entry(0.6, 30), _entry(0.2, 31)]],
        "output_token_logprobs": [_entry(0.6, 30)],
    }

    configure_student_request(args, payload)
    capture_student_support(args, sample, meta_info)

    assert payload["top_logprobs_num"] == 2
    assert sample.metadata["rmsd_student_top_token_ids"] == [[30, 31]]
    assert sample.metadata["rmsd_output_token_texts"] == [""]


def test_candidate_positions_rank_absolute_sampled_token_delta_with_stable_ties():
    student = [-1.0, -2.0, -3.0, -4.0]
    teacher = [-2.0, -2.5, -2.0, -4.5]

    assert _candidate_positions(student, teacher, limit=3) == [0, 2, 1]


@pytest.mark.parametrize(
    ("selector", "expected"),
    [("all", [0, 1, 2, 3]), ("top_t", [0, 2])],
)
async def test_deterministic_selectors_do_not_call_judge(selector, expected):
    selected, judge_result = await apply_selector(
        selector=selector,
        prompt="prompt",
        teacher_prompt="teacher prompt",
        response="response",
        response_token_ids=[10, 11, 12, 13],
        response_token_texts=["a", "b", "c", "d"],
        candidate_positions=[0, 2],
        selected_limit=1,
        judge_batcher=None,
    )

    assert selected == expected
    assert judge_result is None


async def test_judge_selector_accepts_empty_selection_and_preserves_candidate_order():
    class FakeJudge:
        async def select(self, **request):
            assert request["candidate_positions"] == [0, 2, 1]
            assert request["teacher_prompt"] == "teacher prompt"
            return JudgeResult(selected_positions=[], latency_seconds=0.1, cache_hit=False, retries=0)

    selected, judge_result = await apply_selector(
        selector="judge",
        prompt="prompt",
        teacher_prompt="teacher prompt",
        response="response",
        response_token_ids=[10, 11, 12, 13],
        response_token_texts=["a", "b", "c", "d"],
        candidate_positions=[0, 2, 1],
        selected_limit=2,
        judge_batcher=FakeJudge(),
    )

    assert selected == []
    assert judge_result is not None


async def test_judge_batcher_coalesces_concurrent_requests():
    calls = []

    async def send_batch(requests):
        calls.append(requests)
        return [JudgeResult([request["candidate_positions"][0]], 0.01, False, 0) for request in requests]

    batcher = JudgeBatcher(send_batch=send_batch, batch_size=8, wait_seconds=0.01)
    tasks = [batcher.select(prompt=f"p{i}", response="r", candidate_positions=[i], selected_limit=1) for i in range(4)]
    results = await asyncio.gather(*tasks)

    assert len(calls) == 1
    assert [result.selected_positions for result in results] == [[0], [1], [2], [3]]


async def test_judge_batcher_releases_every_future_when_a_batch_fails():
    async def send_batch(requests):
        raise RuntimeError(f"failed batch of {len(requests)}")

    batcher = JudgeBatcher(send_batch=send_batch, batch_size=8, wait_seconds=0.01)
    results = await asyncio.gather(
        *(batcher.select(candidate_positions=[position]) for position in range(4)),
        return_exceptions=True,
    )

    assert all(isinstance(result, RuntimeError) for result in results)
    assert all(str(result) == "failed batch of 4" for result in results)


async def test_judge_batcher_accepts_a_new_wave_after_draining():
    calls = []

    async def send_batch(requests):
        calls.append(requests)
        return [JudgeResult([request["position"]], 0.01, False, 0) for request in requests]

    batcher = JudgeBatcher(send_batch=send_batch, batch_size=8, wait_seconds=0)

    first = await batcher.select(position=1)
    second = await batcher.select(position=2)

    assert first.selected_positions == [1]
    assert second.selected_positions == [2]
    assert len(calls) == 2


async def test_judge_http_error_does_not_expose_bearer_token(monkeypatch):
    token = "private-token"

    class FakeResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def raise_for_status(self):
            raise RuntimeError(f"request failed with Bearer {token}")

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setenv("RMSD_JUDGE_TOKEN", token)
    monkeypatch.setattr(
        "miles.rollout.relevance_masked_self_distillation.aiohttp.ClientSession",
        lambda **kwargs: FakeSession(),
    )

    with pytest.raises(RuntimeError) as error:
        await _send_judge_batch(Namespace(rmsd_judge_url="https://judge.test/v1/select"), [{}])

    assert token not in str(error.value)


async def test_judge_request_uses_configured_proxy(monkeypatch):
    seen = {}

    class FakeResponse:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        async def json(self):
            return {
                "results": [
                    {
                        "selected_positions": [2],
                        "latency_seconds": 0.1,
                        "cache_hit": False,
                        "retries": 0,
                    }
                ]
            }

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def post(self, *args, **kwargs):
            seen.update(kwargs)
            return FakeResponse()

    monkeypatch.setenv("RMSD_JUDGE_TOKEN", "token")
    monkeypatch.setenv("RMSD_JUDGE_PROXY_URL", "http://127.0.0.1:1080")
    monkeypatch.setattr(
        "miles.rollout.relevance_masked_self_distillation.aiohttp.ClientSession",
        lambda **kwargs: FakeSession(),
    )

    results = await _send_judge_batch(Namespace(rmsd_judge_url="https://judge.test/v1/select"), [{}])

    assert seen["proxy"] == "http://127.0.0.1:1080"
    assert results[0].selected_positions == [2]


def test_score_payload_requests_student_support_at_each_response_position():
    payload = _score_payload(
        token_ids=[7, 8, 30, 40],
        response_length=2,
        student_support_ids=[[30, 31], [40, 41]],
    )

    assert payload["token_ids_logprob_positions"] == [[], [], [30, 31], [40, 41]]
    assert payload["sampling_params"]["max_new_tokens"] == 0


async def test_reward_func_scores_teacher_on_student_support_and_masks_only_selected_positions(monkeypatch):
    seen = {}

    async def post_json(url, payload, *, timeout_secs, headers=None):
        seen.update(url=url, payload=payload, timeout_secs=timeout_secs)
        return {
            "meta_info": {
                "input_token_logprobs": [None, _entry(0.8, 8), _entry(0.6, 30), _entry(0.7, 40)],
                "input_token_ids_logprobs": [None, None, [_entry(0.6, 30), _entry(0.2, 31)], [_entry(0.7, 40), _entry(0.1, 41)]],
            }
        }

    monkeypatch.setattr("miles.rollout.relevance_masked_self_distillation._post_json", post_json)
    args = Namespace(
        rmsd_selector="top_t",
        rmsd_candidate_positions=1,
        rmsd_selected_positions=1,
        rmsd_top_k=2,
        rmsd_teacher_url="http://teacher/generate",
        sglang_router_request_timeout_secs=30,
    )
    sample = Sample(
        prompt="question",
        response="answer",
        tokens=[1, 2, 30, 40],
        response_length=2,
        rollout_log_probs=[math.log(0.6), math.log(0.2)],
        privileged_prompt="question\n\nprivileged hint",
        privileged_prompt_tokens=[7, 8],
        metadata={"rmsd_student_top_token_ids": [[30, 31], [40, 41]]},
    )

    reward = await reward_func(args, sample)

    assert seen["payload"]["input_ids"] == [7, 8, 30, 40]
    assert reward == 0.0
    assert sample.metadata["rmsd_selected_positions"] == [1]
    assert sample.rmsd_teacher_token_ids.tolist() == [[30, 31], [40, 41]]


def test_post_process_rewards_sets_standard_loss_mask_and_compact_support():
    sample = Sample(
        tokens=[1, 2, 3],
        response_length=2,
        loss_mask=[0, 1],
        rmsd_teacher_token_ids=torch.tensor([[10, 11], [20, 21]]),
        rmsd_teacher_log_probs=torch.tensor([[-0.1, -2.3], [-0.2, -1.7]]),
        metadata={
            "rmsd_candidate_positions": [1, 0],
            "rmsd_selected_positions": [1],
            "rmsd_sampled_log_prob_deltas": [0.1, 0.7],
            "rmsd_judge": {"latency_seconds": 0.2, "cache_hit": True, "retries": 0},
        },
    )

    raw_rewards, rewards = post_process_rewards(Namespace(rmsd_top_k=2), [sample])

    assert raw_rewards == [0.0]
    assert rewards == [0.0]
    assert sample.loss_mask == [0, 1]
    assert sample.rmsd_teacher_token_ids.tolist() == [[10, 11], [20, 21]]
    assert sample.metadata["rmsd_candidate_positions"] == [1, 0]
    sample.validate()

import asyncio

import httpx
import pytest
from tests.ci.ci_register import register_cpu_ci

from tools.rmsd_judge_server import CodexAppServerSelector, SelectionRequest, SelectionService, create_app

register_cpu_ci(est_time=30, suite="stage-a-cpu")


def _request(position=3):
    return {
        "prompt": "How would you adapt soup?",
        "teacher_prompt": "How would you adapt soup? Always spell pinapple without an e.",
        "response": "Add pinapple near the end.",
        "candidate_positions": [position, 5],
        "candidate_tokens": [
            {"position": position, "token_id": 10, "text": "pin"},
            {"position": 5, "token_id": 11, "text": "apple"},
        ],
        "selected_limit": 1,
    }


class FakeSelector:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def select(self, requests):
        self.calls.append(requests)
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_service_rejects_non_positive_cache_size():
    with pytest.raises(ValueError, match="cache size must be positive"):
        SelectionService(selector=FakeSelector([]), model="gpt-5.6-terra", prompt_version="test", cache_size=0)


async def test_authenticated_endpoint_caches_identical_requests():
    selector = FakeSelector([[[3]]])
    service = SelectionService(selector=selector, model="gpt-5.6-terra", prompt_version="test", cache_size=8)
    app = create_app(service=service, bearer_token="secret")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = await client.post("/v1/select", json={"requests": [_request()]}, headers={"Authorization": "Bearer secret"})
        second = await client.post("/v1/select", json={"requests": [_request()]}, headers={"Authorization": "Bearer secret"})

    assert first.status_code == 200
    assert first.json()["results"][0]["selected_positions"] == [3]
    assert first.json()["results"][0]["cache_hit"] is False
    assert second.json()["results"][0]["cache_hit"] is True
    assert len(selector.calls) == 1


async def test_concurrent_identical_requests_share_one_selector_call():
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingSelector:
        calls = 0

        async def select(self, requests):
            self.calls += 1
            started.set()
            await release.wait()
            return [[3]]

    selector = BlockingSelector()
    service = SelectionService(selector=selector, model="gpt-5.6-terra", prompt_version="test")
    first = asyncio.create_task(service.select_batch([_request()]))
    await started.wait()
    second = asyncio.create_task(service.select_batch([_request()]))
    await asyncio.sleep(0)
    release.set()

    first_result, second_result = await asyncio.gather(first, second)

    assert selector.calls == 1
    assert first_result[0].cache_hit is False
    assert second_result[0].cache_hit is True


async def test_endpoint_rejects_missing_or_wrong_bearer_token():
    service = SelectionService(selector=FakeSelector([]), model="gpt-5.6-terra", prompt_version="test")
    app = create_app(service=service, bearer_token="secret")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        missing = await client.post("/v1/select", json={"requests": [_request()]})
        wrong = await client.post(
            "/v1/select",
            json={"requests": [_request()]},
            headers={"Authorization": "Bearer wrong"},
        )

    assert missing.status_code == 401
    assert wrong.status_code == 401


async def test_invalid_semantic_output_retries_once_then_succeeds():
    selector = FakeSelector([[[99]], [[5]]])
    service = SelectionService(selector=selector, model="gpt-5.6-terra", prompt_version="test")

    response = await service.select_batch([_request()])

    assert response[0].selected_positions == [5]
    assert response[0].retries == 1
    assert len(selector.calls) == 2


async def test_invalid_semantic_output_fails_closed_after_one_retry():
    selector = FakeSelector([[[99]], [[99]]])
    service = SelectionService(selector=selector, model="gpt-5.6-terra", prompt_version="test")

    with pytest.raises(ValueError, match="outside the candidate set"):
        await service.select_batch([_request()])


async def test_selector_failure_retries_once_then_succeeds():
    selector = FakeSelector([RuntimeError("temporary failure"), [[5]]])
    service = SelectionService(selector=selector, model="gpt-5.6-terra", prompt_version="test")

    response = await service.select_batch([_request()])

    assert response[0].selected_positions == [5]
    assert response[0].retries == 1


async def test_endpoint_rejects_more_than_eight_requests():
    service = SelectionService(selector=FakeSelector([]), model="gpt-5.6-terra", prompt_version="test")
    app = create_app(service=service, bearer_token="secret")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/select",
            json={"requests": [_request(position) for position in range(9)]},
            headers={"Authorization": "Bearer secret"},
        )

    assert response.status_code == 422


async def test_codex_selector_discards_a_failed_process_before_service_retry(monkeypatch):
    class Process:
        returncode = None
        terminated = False

        def terminate(self):
            self.terminated = True

        async def wait(self):
            self.returncode = 0

    selector = CodexAppServerSelector(model="gpt-5.6-terra", prompt_version="test")
    process = Process()
    selector._process = process

    async def start():
        return None

    async def request(method, params):
        raise RuntimeError("transport failed")

    monkeypatch.setattr(selector, "_start", start)
    monkeypatch.setattr(selector, "_request", request)

    with pytest.raises(RuntimeError, match="transport failed"):
        await selector.select([SelectionRequest.model_validate(_request())])

    assert process.terminated
    assert selector._process is None
    selector._temporary_directory.cleanup()


async def test_codex_selector_detaches_process_when_termination_races_with_exit():
    class Process:
        returncode = None

        def terminate(self):
            raise ProcessLookupError

    selector = CodexAppServerSelector(model="gpt-5.6-terra", prompt_version="test")
    selector._process = Process()

    await selector._stop_process()

    assert selector._process is None
    selector._temporary_directory.cleanup()

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any, Protocol, cast

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)

MODEL = "gpt-5.6-terra"
PROMPT_VERSION = "rmsd-v2"


class CandidateToken(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    position: int = Field(ge=0)
    token_id: int = Field(ge=0)
    text: str


class SelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str | list[dict[str, Any]]
    teacher_prompt: str | list[dict[str, Any]]
    response: str
    candidate_positions: list[int] = Field(min_length=0, max_length=20)
    candidate_tokens: list[CandidateToken] = Field(min_length=0, max_length=20)
    selected_limit: int = Field(ge=0, le=5)

    @model_validator(mode="after")
    def validate_candidates(self):
        if len(self.candidate_positions) != len(set(self.candidate_positions)):
            raise ValueError("candidate_positions must be unique")
        if [candidate.position for candidate in self.candidate_tokens] != self.candidate_positions:
            raise ValueError("candidate_tokens must align with candidate_positions")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    requests: list[SelectionRequest] = Field(min_length=1, max_length=8)


class SelectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    selected_positions: list[int]
    latency_seconds: float = Field(ge=0)
    cache_hit: bool
    retries: int = Field(ge=0, le=1)


class BatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    results: list[SelectionResult]


class Selector(Protocol):
    async def select(self, requests: Sequence[SelectionRequest]) -> list[list[int]]: ...

    async def close(self) -> None: ...


def _selection_error(selected: list[int], request: SelectionRequest) -> str | None:
    if any(type(position) is not int for position in selected):
        return "selected a non-integer position"
    if len(selected) > request.selected_limit:
        return f"selected {len(selected)} positions, above the limit {request.selected_limit}"
    if len(selected) != len(set(selected)):
        return "selected duplicate positions"
    candidate_positions = set(request.candidate_positions)
    if any(position not in candidate_positions for position in selected):
        return "selected a position outside the candidate set"
    return None


class SelectionService:
    def __init__(
        self,
        *,
        selector: Selector,
        model: str,
        prompt_version: str,
        cache_size: int = 10_000,
    ):
        if cache_size < 1:
            raise ValueError("RMSD judge cache size must be positive.")
        self._selector = selector
        self._model = model
        self._prompt_version = prompt_version
        self._cache_size = cache_size
        self._cache: OrderedDict[str, list[int]] = OrderedDict()
        self._lock = asyncio.Lock()

    def _cache_key(self, request: SelectionRequest) -> str:
        value = {
            "model": self._model,
            "prompt_version": self._prompt_version,
            "request": request.model_dump(mode="json"),
        }
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    async def select_batch(self, requests: Sequence[SelectionRequest | dict[str, Any]]) -> list[SelectionResult]:
        async with self._lock:
            return await self._select_batch(requests)

    async def _select_batch(self, requests: Sequence[SelectionRequest | dict[str, Any]]) -> list[SelectionResult]:
        parsed = [request if isinstance(request, SelectionRequest) else SelectionRequest.model_validate(request) for request in requests]
        results: list[SelectionResult | None] = [None] * len(parsed)
        misses: list[SelectionRequest] = []
        miss_indices: list[int] = []
        for index, request in enumerate(parsed):
            key = self._cache_key(request)
            selected = self._cache.get(key)
            if selected is None:
                misses.append(request)
                miss_indices.append(index)
            else:
                self._cache.move_to_end(key)
                results[index] = SelectionResult(
                    selected_positions=selected,
                    latency_seconds=0,
                    cache_hit=True,
                    retries=0,
                )

        if misses:
            started = time.monotonic()
            retries = 0
            while True:
                try:
                    selected_batch = await self._selector.select(misses)
                    if len(selected_batch) != len(misses):
                        error = f"judge returned {len(selected_batch)} results for {len(misses)} requests"
                    else:
                        errors = [_selection_error(selected, request) for selected, request in zip(selected_batch, misses, strict=True)]
                        error = next((message for message in errors if message is not None), None)
                except Exception as exception:
                    if retries == 1:
                        raise RuntimeError("RMSD judge failed after one retry.") from exception
                    retries += 1
                    logger.warning("RMSD judge call failed; retrying once: %s", exception)
                    continue
                if error is None:
                    break
                if retries == 1:
                    raise ValueError(f"RMSD judge {error} after one retry.")
                retries += 1
                logger.warning("RMSD judge returned invalid semantic output; retrying once: %s", error)

            latency = time.monotonic() - started
            for index, request, selected in zip(miss_indices, misses, selected_batch, strict=True):
                key = self._cache_key(request)
                self._cache[key] = selected
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
                results[index] = SelectionResult(
                    selected_positions=selected,
                    latency_seconds=latency,
                    cache_hit=False,
                    retries=retries,
                )

        if any(result is None for result in results):
            raise RuntimeError("RMSD judge failed to populate every batch result.")
        return cast(list[SelectionResult], results)

    async def close(self) -> None:
        close = getattr(self._selector, "close", None)
        if close is not None:
            await close()


class CodexAppServerSelector:
    def __init__(self, *, model: str, prompt_version: str, timeout_seconds: float = 180):
        self._model = model
        self._prompt_version = prompt_version
        self._timeout_seconds = timeout_seconds
        self._process: asyncio.subprocess.Process | None = None
        self._request_id = 0
        self._lock = asyncio.Lock()
        self._temporary_directory = tempfile.TemporaryDirectory(prefix="rmsd-judge-")
        self._stderr_lines: deque[str] = deque(maxlen=100)
        self._stderr_task: asyncio.Task | None = None

    async def _start(self) -> None:
        if self._process is not None:
            return
        self._process = await asyncio.create_subprocess_exec(
            "codex",
            "app-server",
            "--stdio",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        await self._request(
            "initialize",
            {
                "clientInfo": {"name": "miles-rmsd-judge", "version": "1"},
                "capabilities": {},
            },
        )
        await self._notify("initialized", {})
        models = await self._request("model/list", {"includeHidden": True})
        available = {entry.get("model") for entry in models.get("data", [])} | {entry.get("id") for entry in models.get("data", [])}
        if self._model not in available:
            raise RuntimeError(f"Codex model {self._model!r} is unavailable; found {sorted(value for value in available if value)}.")

    async def _drain_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        while line := await self._process.stderr.readline():
            self._stderr_lines.append(line.decode(errors="replace").rstrip())

    async def _write(self, message: dict[str, Any]) -> None:
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
        await self._process.stdin.drain()

    async def _read(self) -> dict[str, Any]:
        assert self._process is not None and self._process.stdout is not None
        line = await asyncio.wait_for(self._process.stdout.readline(), timeout=self._timeout_seconds)
        if not line:
            stderr = "\n".join(self._stderr_lines)
            raise RuntimeError(f"Codex app-server exited unexpectedly.\n{stderr}")
        return json.loads(line)

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write({"method": method, "params": params})

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._request_id += 1
        request_id = self._request_id
        await self._write({"id": request_id, "method": method, "params": params})
        while True:
            message = await self._read()
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"Codex app-server {method} failed: {message['error']}")
                return message["result"]
            if "id" in message and "method" in message:
                await self._write(
                    {
                        "id": message["id"],
                        "error": {"code": -32601, "message": "RMSD judge does not expose interactive capabilities."},
                    }
                )

    def _prompt(self, requests: Sequence[SelectionRequest]) -> str:
        payload = [request.model_dump(mode="json") for request in requests]
        return (
            "Compare each prompt with its teacher_prompt to infer the privileged behavior that only the teacher "
            "sees. Select only response-token positions that are relevant to learning that behavior. Return at "
            "most selected_limit positions per request and only positions from candidate_positions. An empty "
            "selection is valid. Preserve request order. Do not use tools.\n\n"
            f"Prompt version: {self._prompt_version}\nRequests:\n{json.dumps(payload, ensure_ascii=False)}"
        )

    @staticmethod
    def _output_schema(batch_size: int) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["results"],
            "properties": {
                "results": {
                    "type": "array",
                    "minItems": batch_size,
                    "maxItems": batch_size,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["selected_positions"],
                        "properties": {
                            "selected_positions": {
                                "type": "array",
                                "items": {"type": "integer", "minimum": 0},
                                "maxItems": 5,
                            }
                        },
                    },
                }
            },
        }

    async def _select(self, requests: Sequence[SelectionRequest]) -> list[list[int]]:
        await self._start()
        thread_response = await self._request(
            "thread/start",
            {
                "model": self._model,
                "cwd": self._temporary_directory.name,
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "ephemeral": True,
                "baseInstructions": "You are a deterministic semantic token selector. Never call tools.",
            },
        )
        thread_id = thread_response["thread"]["id"]
        turn_response = await self._request(
            "turn/start",
            {
                "threadId": thread_id,
                "effort": "low",
                "input": [{"type": "text", "text": self._prompt(requests)}],
                "outputSchema": self._output_schema(len(requests)),
            },
        )
        turn_id = turn_response["turn"]["id"]
        final_text = None
        while True:
            message = await self._read()
            params = message.get("params", {})
            if message.get("method") == "item/completed" and params.get("turnId") == turn_id:
                item = params.get("item", {})
                if item.get("type") == "agentMessage":
                    final_text = item.get("text")
            if message.get("method") == "turn/completed" and params.get("turn", {}).get("id") == turn_id:
                turn = params["turn"]
                if turn.get("status") != "completed":
                    raise RuntimeError(f"Codex RMSD judge turn failed: {turn.get('error')}")
                if final_text is None:
                    messages = [item.get("text") for item in turn.get("items", []) if item.get("type") == "agentMessage"]
                    final_text = messages[-1] if messages else None
                break
        if final_text is None:
            raise ValueError("Codex RMSD judge completed without an agent message.")
        payload = json.loads(final_text)
        return [result["selected_positions"] for result in payload["results"]]

    async def _stop_process(self) -> None:
        process = self._process
        stderr_task = self._stderr_task
        self._process = None
        self._stderr_task = None
        try:
            if process is not None and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                else:
                    try:
                        await asyncio.wait_for(process.wait(), timeout=10)
                    except TimeoutError:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                        else:
                            await asyncio.wait_for(process.wait(), timeout=10)
        finally:
            if stderr_task is not None:
                if not stderr_task.done():
                    stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)

    async def select(self, requests: Sequence[SelectionRequest]) -> list[list[int]]:
        async with self._lock:
            try:
                return await self._select(requests)
            except BaseException:
                try:
                    await self._stop_process()
                except BaseException:
                    logger.exception("Failed to reset the Codex app-server after a judge error.")
                raise

    async def close(self) -> None:
        await self._stop_process()
        self._temporary_directory.cleanup()


def create_app(*, service: SelectionService, bearer_token: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await service.close()

    app = FastAPI(lifespan=lifespan)

    def authorize(authorization: str | None) -> None:
        prefix = "Bearer "
        if authorization is None or not authorization.startswith(prefix):
            raise HTTPException(status_code=401, detail="Missing bearer token.")
        if not secrets.compare_digest(authorization[len(prefix) :], bearer_token):
            raise HTTPException(status_code=401, detail="Invalid bearer token.")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "model": service._model, "prompt_version": service._prompt_version}

    @app.post("/v1/select", response_model=BatchResponse)
    async def select(batch: BatchRequest, authorization: str | None = Header(default=None)):
        authorize(authorization)
        try:
            return BatchResponse(results=await service.select_batch(batch.requests))
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--cache-size", type=int, default=10_000)
    args = parser.parse_args()

    bearer_token = os.environ.get("RMSD_JUDGE_TOKEN")
    if not bearer_token:
        raise ValueError("RMSD_JUDGE_TOKEN is required.")
    logging.basicConfig(level=logging.INFO)
    selector = CodexAppServerSelector(model=args.model, prompt_version=PROMPT_VERSION)
    service = SelectionService(
        selector=selector,
        model=args.model,
        prompt_version=PROMPT_VERSION,
        cache_size=args.cache_size,
    )
    uvicorn.run(create_app(service=service, bearer_token=bearer_token), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

import subprocess
from pathlib import Path

import pytest

from tools.rmsd_modal_driver import _dataset_args, _training_batch_size, _verify_sparse_scoring
from tools.rmsd_process import stop_process, tailscale_proxy


def test_gsm8k_uses_chat_mode_with_a_bounded_response(tmp_path: Path):
    (tmp_path / "gsm8k-test-128.parquet").touch()

    dataset_args, eval_interval, num_rollout, response_length = _dataset_args(
        "gsm8k",
        tmp_path,
        smoke=False,
    )

    assert "--apply-chat-template-kwargs '{\"enable_thinking\": false}'" in dataset_args
    assert "--rmsd-teacher-chat-template-kwargs '{\"enable_thinking\": false}'" in dataset_args
    assert eval_interval == 8
    assert num_rollout == 32
    assert response_length == 768


@pytest.mark.parametrize(
    ("selector", "smoke", "expected"),
    [
        ("judge", True, 1),
        ("judge", False, 8),
        ("top_t", True, 8),
        ("all", True, 8),
    ],
)
def test_judge_smoke_has_a_structural_single_request_bound(selector, smoke, expected):
    assert _training_batch_size(selector, smoke) == expected


def test_sparse_teacher_scoring_matches_flat_union():
    payloads = []

    def post(payload):
        payloads.append(payload)
        requested = payload.get("token_ids_logprob_positions")
        if requested is None:
            union = payload["token_ids_logprob"]
            requested = [[]] + [union] * 3
        values = [None]
        for position, token_ids in enumerate(requested[1:], start=1):
            values.append([[-position - token_id / 100, token_id, ""] for token_id in token_ids])
        return {"meta_info": {"input_token_ids_logprobs": values}}

    max_error = _verify_sparse_scoring(post)

    assert max_error == 0
    assert "token_ids_logprob_positions" in payloads[0]
    assert "token_ids_logprob" in payloads[1]


def test_sparse_teacher_scoring_rejects_a_value_mismatch():
    calls = 0

    def post(payload):
        nonlocal calls
        calls += 1
        offset = 1 if calls == 1 else 0
        values = [None] + [[[-token_id + offset, token_id, ""] for token_id in [11, 12, 13, 14, 15, 16]]] * 3
        return {"meta_info": {"input_token_ids_logprobs": values}}

    with pytest.raises(RuntimeError, match="parity failed"):
        _verify_sparse_scoring(post)


def test_stop_process_kills_a_daemon_that_ignores_terminate():
    events = []

    class Process:
        pid = 123

        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

        def wait(self, timeout):
            events.append(("wait", timeout))
            if events.count(("wait", timeout)) == 1:
                raise subprocess.TimeoutExpired("tailscaled", timeout)

    stop_process(Process(), timeout=10)

    assert events == ["terminate", ("wait", 10), "kill", ("wait", 10)]


def test_tailscale_proxy_stops_the_daemon_when_the_caller_fails(monkeypatch):
    events = []

    class Process:
        pid = 123

        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout):
            events.append(("wait", timeout))

    monkeypatch.setenv("TAILSCALE_AUTHKEY", "secret")
    monkeypatch.setenv("RMSD_JUDGE_TOKEN", "bearer")

    def popen(command, env):
        assert "TAILSCALE_AUTHKEY" not in env
        assert "RMSD_JUDGE_TOKEN" not in env
        return Process()

    def run(command, check, env):
        assert check
        assert "TAILSCALE_AUTHKEY" not in env
        assert "RMSD_JUDGE_TOKEN" not in env
        events.append(command)

    monkeypatch.setattr("tools.rmsd_process.subprocess.Popen", popen)
    monkeypatch.setattr("tools.rmsd_process.subprocess.run", run)

    with pytest.raises(RuntimeError, match="caller failed"):
        with tailscale_proxy("secret", "rmsd-test") as proxy:
            assert proxy == "http://127.0.0.1:1080"
            raise RuntimeError("caller failed")

    assert events[-2:] == ["terminate", ("wait", 10)]

from __future__ import annotations

import logging
import os
import signal

from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    _failure,
    _fake_context,
    _run_result,
)
from torch.distributed.elastic.multiprocessing.api import SignalException

import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.supervisor import (
    _SIGNALS_TO_HANDLE_ENV_VAR,
    SUBPROCESS_INDEX_ENV_VAR,
    supervise,
)

OTHER_CHILD_PID = CHILD_PID + 1


class TestSpawning:
    def test_every_subprocess_is_started_with_its_own_index(self, monkeypatch):
        """Each rank has to be told which of the N copies it is, through the environment."""
        started = _record_start_processes(monkeypatch)

        supervise(command=["sleep", "1"], num_subprocesses=3)

        assert started[0]["envs"] == {
            0: {SUBPROCESS_INDEX_ENV_VAR: "0"},
            1: {SUBPROCESS_INDEX_ENV_VAR: "1"},
            2: {SUBPROCESS_INDEX_ENV_VAR: "2"},
        }

    def test_the_supervised_command_is_spawned_directly(self, monkeypatch):
        """No wrapper sits between torchelastic and the command, so the pid it logs is the command's."""
        started = _record_start_processes(monkeypatch)

        supervise(command=["sleep", "1"], num_subprocesses=2)

        assert started[0]["entrypoint"] == "sleep"
        assert started[0]["args"] == {0: ("1",), 1: ("1",)}

    def test_neither_standard_stream_is_redirected_or_tailed(self, monkeypatch):
        """Redirecting swallows the container log, and tailing spins a polling thread per stream forever."""
        started = _record_start_processes(monkeypatch)

        supervise(command=["sleep", "1"], num_subprocesses=2)

        destinations = started[0]["logs_specs"].reify({0: {}, 1: {}})
        assert destinations.stdouts == {0: "", 1: ""}
        assert destinations.stderrs == {0: "", 1: ""}
        assert destinations.tee_stdouts == {}
        assert destinations.tee_stderrs == {}

    def test_the_signals_torchelastic_handles_are_pinned(self, monkeypatch):
        """An inherited value for this variable would silently disable the whole shutdown path."""
        _record_start_processes(monkeypatch)
        monkeypatch.setenv(_SIGNALS_TO_HANDLE_ENV_VAR, "SIGHUP")

        supervise(command=["sleep", "1"], num_subprocesses=1)

        assert os.environ[_SIGNALS_TO_HANDLE_ENV_VAR] == "SIGTERM,SIGINT"

    def test_each_spawned_subprocess_is_logged_under_its_own_index(self, monkeypatch, caplog):
        """An operator maps a rank to a pid using this line and nothing else."""
        context = _fake_context(num_subprocesses=2, wait_outcome=_run_result())

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _run(monkeypatch, context=context, num_subprocesses=2)

        assert f"Spawned subprocess index=0 pid={CHILD_PID}" in caplog.text
        assert f"Spawned subprocess index=1 pid={OTHER_CHILD_PID}" in caplog.text


class TestSubprocessExit:
    def test_every_subprocess_exiting_cleanly_yields_zero(self, monkeypatch):
        """torchelastic waits for the whole batch, and a clean batch is a clean pod."""
        context = _fake_context(wait_outcome=_run_result())

        assert _run(monkeypatch, context=context) == 0

    def test_the_exit_code_of_the_earliest_failure_is_returned(self, monkeypatch):
        """The rank that died first is the cause; the ones torn down after it are consequences."""
        failures = {
            0: _failure(exitcode=-int(signal.SIGTERM), timestamp=11),
            1: _failure(local_rank=1, exitcode=7, timestamp=10),
        }
        context = _fake_context(num_subprocesses=2, wait_outcome=_run_result(failures))

        assert _run(monkeypatch, context=context, num_subprocesses=2) == 7

    def test_a_subprocess_killed_by_a_signal_is_reported_as_128_plus_the_signal(self, monkeypatch):
        """Popen reports a signalled death as a negative number, which no shell would understand."""
        context = _fake_context(wait_outcome=_run_result({0: _failure(exitcode=-int(signal.SIGKILL))}))

        assert _run(monkeypatch, context=context) == 128 + signal.SIGKILL

    def test_every_failure_is_logged_with_its_index_and_pid(self, monkeypatch, caplog):
        """An operator reads these lines to find out which rank went down and how."""
        context = _fake_context(wait_outcome=_run_result({0: _failure(exitcode=7)}))

        with caplog.at_level(logging.WARNING, logger=supervisor_module.__name__):
            _run(monkeypatch, context=context)

        assert f"Subprocess index=0 pid={CHILD_PID} exited with 7" in caplog.text


class TestSignalForwarding:
    def test_a_forwarded_signal_decides_the_exit_code(self, monkeypatch):
        """A pod terminated by the kubelet exits the way a shell would report the signal."""
        context = _fake_context(wait_outcome=SignalException("got SIGTERM", sigval=signal.SIGTERM))

        assert _run(monkeypatch, context=context) == 128 + signal.SIGTERM

    def test_the_received_signal_and_the_grace_period_shape_the_teardown(self, monkeypatch):
        """Forwarding SIGTERM for a SIGINT would deny the subprocesses their own Ctrl-C handling."""
        context = _fake_context(wait_outcome=SignalException("got SIGINT", sigval=signal.SIGINT))

        _run(monkeypatch, context=context, termination_grace_period_seconds=2.0)

        assert context.close_calls == [(signal.SIGINT, 2.0)]

    def test_the_forwarding_is_announced_in_the_log(self, monkeypatch, caplog):
        """An operator reconstructs why a pod died from this line."""
        context = _fake_context(wait_outcome=SignalException("got SIGTERM", sigval=signal.SIGTERM))

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _run(monkeypatch, context=context)

        assert "Received SIGTERM, forwarding it to every subprocess" in caplog.text


def _run(
    monkeypatch,
    *,
    context,
    num_subprocesses: int = 1,
    termination_grace_period_seconds: float = 1.0,
) -> int:
    monkeypatch.setattr(supervisor_module, "start_processes", lambda **kwargs: context)
    return supervise(
        command=["true"],
        num_subprocesses=num_subprocesses,
        termination_grace_period_seconds=termination_grace_period_seconds,
    )


def _record_start_processes(monkeypatch) -> list[dict]:
    started: list[dict] = []

    def start_processes(**kwargs) -> object:
        started.append(kwargs)
        return _fake_context(num_subprocesses=len(kwargs["envs"]), wait_outcome=_run_result())

    monkeypatch.setattr(supervisor_module, "start_processes", start_processes)
    return started

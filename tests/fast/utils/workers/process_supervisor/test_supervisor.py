from __future__ import annotations

import logging
import os
import signal
import sys

from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    _advancing_clock,
    _fake_context,
    _killpg_spy,
    _raise_os_error,
    _signal_during_sleep,
    _sleep_spy,
)
from torch.distributed.elastic.multiprocessing.api import SignalException

import miles.utils.workers.process_supervisor.subprocess_entrypoint as subprocess_entrypoint
import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.supervisor import (
    _POLL_INTERVAL_SECONDS,
    _SIGNALS_TO_HANDLE_ENV_VAR,
    SUBPROCESS_INDEX_ENV_VAR,
    ProcessSupervisor,
)

OTHER_CHILD_PID = CHILD_PID + 1
PROBE_SIGNAL = 0


class TestSpawning:
    def test_every_subprocess_is_started_with_its_own_index(self, monkeypatch):
        """Each rank has to be told which of the N copies it is, through the environment."""
        started = _record_start_processes(monkeypatch)

        _supervisor(num_subprocesses=3)._spawn_all()

        assert started[0]["envs"] == {
            0: {SUBPROCESS_INDEX_ENV_VAR: "0"},
            1: {SUBPROCESS_INDEX_ENV_VAR: "1"},
            2: {SUBPROCESS_INDEX_ENV_VAR: "2"},
        }

    def test_the_supervised_command_runs_behind_the_parent_death_signal_shim(self, monkeypatch):
        """The shim arms the kernel fate-share and only then becomes the supervised command."""
        started = _record_start_processes(monkeypatch)

        _supervisor(command=["sleep", "1"], num_subprocesses=2)._spawn_all()

        expected_args = ("-m", subprocess_entrypoint.__name__, str(os.getpid()), "sleep", "1")
        assert started[0]["entrypoint"] == sys.executable
        assert started[0]["args"] == {0: expected_args, 1: expected_args}

    def test_neither_standard_stream_is_redirected_or_tailed(self, monkeypatch):
        """Redirecting swallows the container log, and tailing spins a polling thread per stream forever."""
        started = _record_start_processes(monkeypatch)

        _supervisor(num_subprocesses=2)._spawn_all()

        destinations = started[0]["logs_specs"].reify({0: {}, 1: {}})
        assert destinations.stdouts == {0: "", 1: ""}
        assert destinations.stderrs == {0: "", 1: ""}
        assert destinations.tee_stdouts == {}
        assert destinations.tee_stderrs == {}

    def test_the_signals_torchelastic_handles_are_pinned(self, monkeypatch):
        """An inherited value for this variable would silently disable the whole shutdown path."""
        _record_start_processes(monkeypatch)
        monkeypatch.setenv(_SIGNALS_TO_HANDLE_ENV_VAR, "SIGHUP")

        _supervisor()._spawn_all()

        assert os.environ[_SIGNALS_TO_HANDLE_ENV_VAR] == "SIGTERM,SIGINT"

    def test_each_spawned_subprocess_is_logged_under_its_own_index(self, monkeypatch, caplog):
        """An operator maps a rank to a pid using this line and nothing else."""
        _record_start_processes(monkeypatch)

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _supervisor(num_subprocesses=2)._spawn_all()

        assert f"Spawned subprocess index=0 pid={CHILD_PID}" in caplog.text
        assert f"Spawned subprocess index=1 pid={OTHER_CHILD_PID}" in caplog.text

    def test_a_command_that_cannot_be_spawned_at_all_exits_nonzero(self, monkeypatch, caplog):
        """A pod whose entrypoint cannot start must fail rather than hang."""
        monkeypatch.setattr(supervisor_module, "start_processes", _raise_os_error)

        with caplog.at_level(logging.ERROR, logger=supervisor_module.__name__):
            exit_code = _supervisor().run()

        assert exit_code == 1
        assert "Traceback (most recent call last)" in caplog.text


class TestSubprocessExit:
    def test_the_first_failing_exit_code_of_the_batch_is_returned(self, monkeypatch):
        """One failing rank decides the container's exit code even beside a rank that succeeded."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID, OTHER_CHILD_PID})
        context = _fake_context(poll_results={0: [0], 1: [7]})

        assert _supervisor(num_subprocesses=2)._supervise(context) == 7

    def test_a_subprocess_that_exits_zero_takes_the_others_down(self, monkeypatch):
        """A rank leaving cleanly still makes the rest useless, so they are terminated too."""
        sent = _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID, OTHER_CHILD_PID})
        context = _fake_context(poll_results={0: [0], 1: [None]})

        exit_code = _supervisor(num_subprocesses=2)._supervise(context)

        assert exit_code == 0
        assert (OTHER_CHILD_PID, signal.SIGTERM) in sent

    def test_a_subprocess_killed_by_a_signal_is_reported_as_128_plus_the_signal(self, monkeypatch):
        """Popen reports a signalled death as a negative number, which no shell would understand."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        context = _fake_context(poll_results={0: [-int(signal.SIGKILL)]})

        assert _supervisor()._supervise(context) == 128 + signal.SIGKILL

    def test_the_exit_is_logged_with_the_index_and_pid_that_died(self, monkeypatch, caplog):
        """An operator reads this line to find out which rank went down first."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        context = _fake_context(poll_results={0: [7]})

        with caplog.at_level(logging.WARNING, logger=supervisor_module.__name__):
            _supervisor()._supervise(context)

        assert f"Subprocess index=0 pid={CHILD_PID} exited with 7" in caplog.text

    def test_the_loop_sleeps_between_polls_rather_than_spinning(self, monkeypatch):
        """Polling with no sleep would burn a whole core for the lifetime of the pod."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        durations = _sleep_spy(monkeypatch)
        context = _fake_context(poll_results={0: [None, None, 0]})

        _supervisor()._supervise(context)

        assert durations == [_POLL_INTERVAL_SECONDS, _POLL_INTERVAL_SECONDS]

    def test_a_subprocess_still_running_does_not_end_the_loop(self, monkeypatch):
        """Nothing has happened yet while every rank is alive, so the supervisor keeps waiting."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID, OTHER_CHILD_PID})
        _sleep_spy(monkeypatch)
        context = _fake_context(poll_results={0: [None, 0], 1: [None, None, 3]})

        assert _supervisor(num_subprocesses=2)._supervise(context) == 0


class TestSignalForwarding:
    def test_a_forwarded_signal_decides_the_exit_code(self, monkeypatch):
        """A pod terminated by the kubelet exits the way a shell would report the signal."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        _raise_signal_exception(monkeypatch, signal.SIGTERM)
        context = _fake_context(poll_results={0: [None]})

        assert _run(monkeypatch, context=context) == 128 + signal.SIGTERM

    def test_the_received_signal_is_the_one_forwarded(self, monkeypatch):
        """Forwarding SIGTERM for a SIGINT would deny the subprocesses their own Ctrl-C handling."""
        sent = _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        _raise_signal_exception(monkeypatch, signal.SIGINT)
        context = _fake_context(poll_results={0: [None]})

        _run(monkeypatch, context=context)

        assert (CHILD_PID, signal.SIGINT) in sent
        assert (CHILD_PID, signal.SIGTERM) not in sent

    def test_a_signal_arriving_while_spawning_is_still_the_exit_code(self, monkeypatch):
        """torchelastic installs its handlers before it spawns, so a SIGTERM can land that early."""

        def start_processes(**kwargs) -> None:
            raise SignalException("got SIGTERM", sigval=signal.SIGTERM)

        monkeypatch.setattr(supervisor_module, "start_processes", start_processes)

        assert _supervisor().run() == 128 + signal.SIGTERM

    def test_the_forwarding_is_announced_in_the_log(self, monkeypatch, caplog):
        """An operator reconstructs why a pod died from this line."""
        _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        _raise_signal_exception(monkeypatch, signal.SIGTERM)
        context = _fake_context(poll_results={0: [None]})

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _run(monkeypatch, context=context)

        assert "Received SIGTERM, forwarding it to every subprocess" in caplog.text


class TestShutdown:
    def test_the_group_of_an_already_exited_subprocess_is_signalled_too(self, monkeypatch):
        """Nothing else signals that group, so the descendants it left behind would never be told to stop."""
        sent = _killpg_spy(monkeypatch, missing_group_ids={OTHER_CHILD_PID})
        _sleep_spy(monkeypatch)
        _advancing_clock(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [None]})

        _supervisor(num_subprocesses=2)._supervise(context)

        assert (CHILD_PID, signal.SIGTERM) in sent

    def test_a_group_still_alive_when_the_grace_period_expires_is_killed(self, monkeypatch):
        """A descendant that outlived the grace period is the last thing holding GPU memory."""
        sent = _killpg_spy(monkeypatch)
        _sleep_spy(monkeypatch)
        _advancing_clock(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [None]})

        _supervisor(num_subprocesses=2)._supervise(context)

        assert sent[-2:] == [(CHILD_PID, signal.SIGKILL), (OTHER_CHILD_PID, signal.SIGKILL)]

    def test_a_group_that_exits_within_the_grace_period_is_never_killed(self, monkeypatch):
        """SIGKILLing a pid nobody owns any more would hit whatever process recycled that number."""
        sent = _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        _sleep_spy(monkeypatch)
        _advancing_clock(monkeypatch)
        context = _fake_context(poll_results={0: [0]})

        _supervisor()._supervise(context)

        assert (CHILD_PID, signal.SIGKILL) not in sent

    def test_the_kill_waits_for_the_grace_period_instead_of_following_the_signal(self, monkeypatch):
        """torchelastic returns as soon as its own children are gone, which is not what was promised."""
        sent = _killpg_spy(monkeypatch)
        _sleep_spy(monkeypatch)
        _advancing_clock(monkeypatch, step_seconds=0.4)
        context = _fake_context(poll_results={0: [0]})

        _supervisor(termination_grace_period_seconds=2.0)._supervise(context)

        before_the_kill = sent[: sent.index((CHILD_PID, signal.SIGKILL))]
        assert len([call for call in before_the_kill if call[1] == PROBE_SIGNAL]) >= 2

    def test_an_exit_triggered_shutdown_keeps_its_exit_code_when_a_signal_arrives(self, monkeypatch):
        """The first cause of the shutdown is what the container reports, not whatever interrupted it."""
        _killpg_spy(monkeypatch)
        _signal_during_sleep(monkeypatch, signal.SIGINT)
        _advancing_clock(monkeypatch, step_seconds=0.4)
        context = _fake_context(poll_results={0: [7]})

        assert _supervisor()._supervise(context) == 7

    def test_a_signal_arriving_during_the_shutdown_is_forwarded_too(self, monkeypatch):
        """A second Ctrl-C has to reach the subprocesses rather than kill the supervisor itself."""
        sent = _killpg_spy(monkeypatch)
        _signal_during_sleep(monkeypatch, signal.SIGINT)
        _advancing_clock(monkeypatch, step_seconds=0.4)
        context = _fake_context(poll_results={0: [7]})

        _supervisor()._supervise(context)

        assert (CHILD_PID, signal.SIGINT) in sent

    def test_a_signal_arriving_during_the_shutdown_does_not_skip_the_kill(self, monkeypatch):
        """An exception escaping here would leave every descendant running with nobody watching."""
        sent = _killpg_spy(monkeypatch)
        _signal_during_sleep(monkeypatch, signal.SIGINT)
        _advancing_clock(monkeypatch, step_seconds=0.4)
        context = _fake_context(poll_results={0: [7]})

        _supervisor()._supervise(context)

        assert sent[-1] == (CHILD_PID, signal.SIGKILL)


def _supervisor(
    *,
    command: list[str] | None = None,
    num_subprocesses: int = 1,
    termination_grace_period_seconds: float = 1.0,
) -> ProcessSupervisor:
    return ProcessSupervisor(
        command=command or ["true"],
        num_subprocesses=num_subprocesses,
        termination_grace_period_seconds=termination_grace_period_seconds,
    )


def _run(monkeypatch, *, context) -> int:
    monkeypatch.setattr(supervisor_module, "start_processes", lambda **kwargs: context)
    return _supervisor().run()


def _record_start_processes(monkeypatch) -> list[dict]:
    started: list[dict] = []

    def start_processes(**kwargs) -> object:
        started.append(kwargs)
        return _fake_context(poll_results=dict.fromkeys(kwargs["envs"], [None]))

    monkeypatch.setattr(supervisor_module, "start_processes", start_processes)
    return started


def _raise_signal_exception(monkeypatch, received_signal: signal.Signals) -> None:
    def sleep(duration: float) -> None:
        raise SignalException(f"got {received_signal}", sigval=received_signal)

    monkeypatch.setattr(supervisor_module.time, "sleep", sleep)

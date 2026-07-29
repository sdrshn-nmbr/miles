from __future__ import annotations

import logging
import os
import signal
import sys

from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    _fake_context,
    _killpg_spy,
    _raise_os_error,
    _sleep_spy,
)
from torch.distributed.elastic.multiprocessing.api import SignalException

import miles.utils.workers.process_supervisor.subprocess_entrypoint as subprocess_entrypoint
import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.supervisor import (
    _POLL_INTERVAL_SECONDS,
    SUBPROCESS_INDEX_ENV_VAR,
    ProcessSupervisor,
    abandoned_process_group_ids,
    exit_codes_of_finished_subprocesses,
)

GRACE_PERIOD_SECONDS = 1.5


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

    def test_neither_standard_stream_is_redirected_to_a_log_directory(self, monkeypatch):
        """Container logs come from the subprocesses, so torchelastic must not capture them."""
        started = _record_start_processes(monkeypatch)

        _supervisor()._spawn_all()

        assert started[0]["logs_specs"].root_log_dir == os.devnull

    def test_each_spawned_subprocess_is_logged_under_its_own_index(self, monkeypatch, caplog):
        """An operator maps a rank to a pid using this line and nothing else."""
        monkeypatch.setattr(
            supervisor_module,
            "start_processes",
            lambda **kwargs: _fake_context(poll_results={0: [None], 1: [None]}),
        )

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _supervisor(num_subprocesses=2)._spawn_all()

        assert f"Spawned subprocess index=0 pid={CHILD_PID}" in caplog.text
        assert f"Spawned subprocess index=1 pid={CHILD_PID + 1}" in caplog.text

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
        _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [7]})

        assert _supervisor(num_subprocesses=2)._supervise(context) == 7

    def test_a_subprocess_that_exits_zero_takes_the_others_down(self, monkeypatch):
        """A rank leaving cleanly still makes the rest useless, so they are terminated too."""
        _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [None]})

        exit_code = _supervisor(num_subprocesses=2)._supervise(context)

        assert exit_code == 0
        assert context.closed == [(signal.SIGTERM, GRACE_PERIOD_SECONDS)]

    def test_a_subprocess_killed_by_a_signal_is_reported_as_128_plus_the_signal(self, monkeypatch):
        """Popen reports a signalled death as a negative number, which no shell would understand."""
        _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [-int(signal.SIGKILL)]})

        assert _supervisor()._supervise(context) == 128 + signal.SIGKILL

    def test_the_exit_is_logged_with_the_index_and_pid_that_died(self, monkeypatch, caplog):
        """An operator reads this line to find out which rank went down first."""
        _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [7]})

        with caplog.at_level(logging.WARNING, logger=supervisor_module.__name__):
            _supervisor()._supervise(context)

        assert f"Subprocess index=0 pid={CHILD_PID} exited with 7" in caplog.text

    def test_the_loop_sleeps_between_polls_rather_than_spinning(self, monkeypatch):
        """Polling with no sleep would burn a whole core for the lifetime of the pod."""
        _killpg_spy(monkeypatch)
        durations = _sleep_spy(monkeypatch)
        context = _fake_context(poll_results={0: [None, None, 0]})

        _supervisor()._supervise(context)

        assert durations == [_POLL_INTERVAL_SECONDS, _POLL_INTERVAL_SECONDS]

    def test_a_subprocess_still_running_does_not_end_the_loop(self, monkeypatch):
        """Nothing has happened yet while every rank is alive, so the supervisor keeps waiting."""
        _killpg_spy(monkeypatch)
        _sleep_spy(monkeypatch)
        context = _fake_context(poll_results={0: [None, 0], 1: [None, None, 3]})

        assert _supervisor(num_subprocesses=2)._supervise(context) == 0


class TestSignalForwarding:
    def test_a_forwarded_signal_decides_the_exit_code(self, monkeypatch):
        """A pod terminated by the kubelet exits the way a shell would report the signal."""
        _killpg_spy(monkeypatch)
        _raise_signal_exception(monkeypatch, signal.SIGTERM)
        context = _fake_context(poll_results={0: [None]})

        assert _run(monkeypatch, context=context) == 128 + signal.SIGTERM

    def test_the_received_signal_is_the_one_forwarded(self, monkeypatch):
        """Forwarding SIGTERM for a SIGINT would deny the subprocesses their own Ctrl-C handling."""
        _killpg_spy(monkeypatch)
        _raise_signal_exception(monkeypatch, signal.SIGINT)
        context = _fake_context(poll_results={0: [None]})

        _run(monkeypatch, context=context)

        assert context.closed == [(signal.SIGINT, GRACE_PERIOD_SECONDS)]

    def test_a_signal_arriving_while_spawning_is_still_the_exit_code(self, monkeypatch):
        """torchelastic installs its handlers before it spawns, so a SIGTERM can land that early."""

        def start_processes(**kwargs) -> None:
            raise SignalException("got SIGTERM", sigval=signal.SIGTERM)

        monkeypatch.setattr(supervisor_module, "start_processes", start_processes)

        assert _supervisor().run() == 128 + signal.SIGTERM

    def test_the_forwarding_is_announced_in_the_log(self, monkeypatch, caplog):
        """An operator reconstructs why a pod died from this line."""
        _killpg_spy(monkeypatch)
        _raise_signal_exception(monkeypatch, signal.SIGTERM)
        context = _fake_context(poll_results={0: [None]})

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            _run(monkeypatch, context=context)

        assert "Received SIGTERM, forwarding it to every subprocess" in caplog.text


class TestProcessGroupSweep:
    def test_the_group_of_an_already_exited_subprocess_is_signalled_too(self, monkeypatch):
        """torchelastic skips those groups, so descendants left behind would never be told to stop."""
        sent = _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [None]})

        _supervisor(num_subprocesses=2)._supervise(context)

        assert (CHILD_PID, signal.SIGTERM) in sent
        assert (CHILD_PID + 1, signal.SIGTERM) not in sent

    def test_every_group_gets_a_final_sigkill_once_the_grace_period_is_over(self, monkeypatch):
        """A descendant that outlived the grace period is the last thing holding GPU memory."""
        sent = _killpg_spy(monkeypatch)
        context = _fake_context(poll_results={0: [0], 1: [None]})

        _supervisor(num_subprocesses=2)._supervise(context)

        assert sent[-2:] == [(CHILD_PID, signal.SIGKILL), (CHILD_PID + 1, signal.SIGKILL)]

    def test_the_final_sigkill_comes_after_the_grace_period_not_before(self, monkeypatch):
        """Killing before torchelastic has waited would deny every subprocess its grace period."""
        order: list[str] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: order.append(f"kill:{sent_signal}"))
        context = _fake_context(poll_results={0: [0]})
        context.on_close = lambda: order.append("close")

        _supervisor()._supervise(context)

        assert order == [f"kill:{int(signal.SIGTERM)}", "close", f"kill:{int(signal.SIGKILL)}"]

    def test_a_group_that_is_already_gone_does_not_stop_the_sweep(self, monkeypatch):
        """The leader of a group usually dies before the sweep, which is not an error."""
        sent = _killpg_spy(monkeypatch, missing_group_ids={CHILD_PID})
        context = _fake_context(poll_results={0: [0], 1: [None]})

        _supervisor(num_subprocesses=2)._supervise(context)

        assert (CHILD_PID + 1, signal.SIGKILL) in sent


class TestAbandonedProcessGroupIds:
    def test_only_the_groups_whose_subprocess_exited_are_reported(self):
        """A group whose leader still runs is torchelastic's business, not ours."""
        context = _fake_context(poll_results={0: [0], 1: [None], 2: [7]})

        assert abandoned_process_group_ids(context) == [CHILD_PID, CHILD_PID + 2]

    def test_nothing_is_reported_while_every_subprocess_runs(self):
        """A shutdown started by a signal has no abandoned group to clean up."""
        context = _fake_context(poll_results={0: [None], 1: [None]})

        assert abandoned_process_group_ids(context) == []


class TestExitCodesOfFinishedSubprocesses:
    def test_only_the_subprocesses_that_finished_are_reported(self):
        """A rank that is still running has no exit code to propagate yet."""
        context = _fake_context(poll_results={0: [None], 1: [3], 2: [None]})

        assert exit_codes_of_finished_subprocesses(context) == {1: 3}

    def test_nothing_is_reported_while_every_subprocess_runs(self):
        """An empty result is what keeps the supervise loop polling."""
        context = _fake_context(poll_results={0: [None], 1: [None]})

        assert exit_codes_of_finished_subprocesses(context) == {}

    def test_a_signalled_death_is_translated_for_every_subprocess(self):
        """The translation belongs to the collector so no caller has to remember it."""
        context = _fake_context(poll_results={0: [-int(signal.SIGTERM)], 1: [0]})

        assert exit_codes_of_finished_subprocesses(context) == {0: 128 + signal.SIGTERM, 1: 0}


def _supervisor(*, command: list[str] | None = None, num_subprocesses: int = 1) -> ProcessSupervisor:
    return ProcessSupervisor(
        command=command or ["true"],
        num_subprocesses=num_subprocesses,
        termination_grace_period_seconds=GRACE_PERIOD_SECONDS,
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

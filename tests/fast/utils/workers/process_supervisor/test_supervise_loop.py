from __future__ import annotations

import logging
import os
import signal
import time

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    FOURTH_PROCESS_GROUP_ID,
    ORPHAN_PID,
    OTHER_CHILD_PID,
    OTHER_PROCESS_GROUP_ID,
    PROCESS_GROUP_ID,
    THIRD_PROCESS_GROUP_ID,
    _fake_process,
    _killpg_missing_for,
    _killpg_raising,
    _raise_runtime_error,
    _reap_once,
    _shutting_down_supervisor,
    _supervisor_with_group,
    _WaitpidSpy,
)

import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.supervised_process import signal_all_groups
from miles.utils.workers.process_supervisor.supervisor import ProcessSupervisor, _Shutdown


class TestOrphanReaping:
    def test_orphans_are_reaped_without_starting_a_shutdown(self, monkeypatch, caplog):
        """Processes reparented onto the supervisor are reaped but are not mistaken for subprocesses."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        spy = _WaitpidSpy([(ORPHAN_PID, 0), (0, 0)])
        monkeypatch.setattr(os, "waitpid", spy)

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            supervisor._reap_exited_processes()

        assert supervisor._shutdown is None
        assert spy.calls == [(-1, os.WNOHANG), (-1, os.WNOHANG)]
        assert f"Reaped orphan process pid={ORPHAN_PID} exit_code=0" in caplog.text

    def test_an_exit_collected_before_an_empty_child_table_still_shuts_down(self, monkeypatch):
        """A ChildProcessError arriving after a real exit must not discard that exit code."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._processes = [_fake_process(CHILD_PID)]
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(CHILD_PID, 7 << 8), ChildProcessError()]))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 7

    def test_a_failure_anywhere_in_the_batch_beats_a_success(self, monkeypatch):
        """Reaping is unordered, so one failing rank in a batch decides the container's exit code."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._processes = [_fake_process(CHILD_PID), _fake_process(OTHER_CHILD_PID, index=1)]
        monkeypatch.setattr(
            os,
            "waitpid",
            _WaitpidSpy([(CHILD_PID, 0), (ORPHAN_PID, 9 << 8), (OTHER_CHILD_PID, 7 << 8), (0, 0)]),
        )

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 7

    def test_an_orphan_reaped_beside_a_subprocess_does_not_supply_the_exit_code(self, monkeypatch):
        """A reparented process dying badly must not be mistaken for a rank failing."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._processes = [_fake_process(CHILD_PID)]
        wait_results = iter([(ORPHAN_PID, 9 << 8), (CHILD_PID, 3 << 8), (0, 0)])
        monkeypatch.setattr(os, "waitpid", lambda pid, options: next(wait_results))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 3

    def test_a_reaped_subprocess_stops_being_live_and_records_its_code(self, monkeypatch):
        """The loop terminates on an empty live set, so a reaped process must be removed from it."""
        probe = _supervisor_with_group(monkeypatch)
        process = _fake_process(CHILD_PID)
        probe.supervisor._processes = [process]
        monkeypatch.setattr(os, "waitpid", _reap_once(CHILD_PID, 3 << 8))

        probe.supervisor._reap_exited_processes()

        assert process.is_running is False
        assert process.popen.returncode == 3

    def test_an_unexpected_wait_failure_is_not_mistaken_for_an_empty_child_table(self, monkeypatch):
        """Only "no children left" ends the loop quietly; any other OS error is a real problem."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([OSError("wait failed")]))

        with pytest.raises(OSError):
            supervisor._reap_exited_processes()

    def test_the_earliest_failing_exit_in_the_batch_is_the_one_reported(self, monkeypatch):
        """The batch keeps reap order, so the exit code must come from its front, not its back."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._processes = [_fake_process(CHILD_PID), _fake_process(OTHER_CHILD_PID, index=1)]
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(CHILD_PID, 7 << 8), (OTHER_CHILD_PID, 9 << 8), (0, 0)]))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 7

    def test_reaping_stops_when_there_is_nothing_left_to_reap(self, monkeypatch):
        """A ChildProcessError from waitpid ends the reap loop instead of propagating."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        spy = _WaitpidSpy([ChildProcessError()])
        monkeypatch.setattr(os, "waitpid", spy)

        supervisor._reap_exited_processes()

        assert supervisor._shutdown is None
        assert spy.calls == [(-1, os.WNOHANG)]


class TestGracePeriodEscalation:
    def test_nothing_is_escalated_without_a_shutdown(self, monkeypatch):
        """Healthy subprocesses are never SIGKILLed."""
        probe = _supervisor_with_group(monkeypatch)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == []

    def test_nothing_is_escalated_before_the_deadline(self, monkeypatch):
        """A subprocess still inside its grace period is left to exit on its own."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, grace_period_seconds=60.0)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == []

    def test_an_expired_deadline_sigkills_every_group(self, monkeypatch):
        """Once the grace period is over the remaining process groups are killed outright."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, grace_period_seconds=-1.0)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]
        assert probe.supervisor._shutdown.sigkill_sent is True

    def test_the_sigkill_is_sent_only_once(self, monkeypatch):
        """Later loop iterations must not keep re-killing groups that are already gone."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, grace_period_seconds=-1.0)

        probe.supervisor._escalate_if_grace_period_expired()
        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]

    def test_reaching_the_deadline_exactly_is_already_expired(self, monkeypatch):
        """Waiting one more loop iteration at the deadline would overrun the pod's own deadline."""
        probe = _supervisor_with_group(monkeypatch)
        frozen_now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: frozen_now)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, grace_period_seconds=0.0)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]

    def test_a_broadcast_that_fails_still_counts_as_escalated(self, monkeypatch):
        """A broadcast that raised must still leave the escalation marked as done."""
        supervisor = _shutting_down_supervisor()
        supervisor._shutdown.kill_deadline = time.monotonic() - 1.0
        monkeypatch.setattr(os, "killpg", _killpg_raising(OSError("broadcast failed")))

        with pytest.raises(OSError):
            supervisor._escalate_if_grace_period_expired()

        assert supervisor._shutdown.sigkill_sent is True


class TestDescendantGracePeriod:
    def test_a_supervisor_that_is_not_shutting_down_waits_for_no_descendants(self):
        """Descendants only hold the loop open while a shutdown is in flight."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._processes = [_fake_process(PROCESS_GROUP_ID)]

        assert supervisor._descendants_still_within_grace_period() is False

    def test_the_loop_ends_when_the_last_group_is_gone(self, monkeypatch):
        """With no descendant left there is nothing to wait for."""
        supervisor = _shutting_down_supervisor()
        monkeypatch.setattr(os, "killpg", _killpg_missing_for({PROCESS_GROUP_ID}))

        assert supervisor._descendants_still_within_grace_period() is False

    def test_nothing_is_awaited_once_sigkill_has_been_sent(self, monkeypatch):
        """After the SIGKILL the supervisor stops waiting instead of hanging on a stubborn descendant."""
        supervisor = _shutting_down_supervisor()
        supervisor._shutdown.sigkill_sent = True
        probed: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append(pid))

        assert supervisor._descendants_still_within_grace_period() is False
        assert probed == []

    def test_no_group_is_probed_before_a_shutdown_starts(self, monkeypatch):
        """Probing stale group ids while everything is healthy is pointless and racy."""
        supervisor = _shutting_down_supervisor()
        supervisor._shutdown = None
        probed: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append(pid))

        assert supervisor._descendants_still_within_grace_period() is False
        assert probed == []

    def test_only_the_surviving_groups_are_probed_again(self, monkeypatch):
        """A group probed as gone is remembered rather than probed on every later pass."""
        supervisor = _shutting_down_supervisor()
        supervisor._processes = [
            _fake_process(PROCESS_GROUP_ID),
            _fake_process(OTHER_PROCESS_GROUP_ID, index=1),
            _fake_process(THIRD_PROCESS_GROUP_ID, index=2),
        ]
        monkeypatch.setattr(os, "killpg", _killpg_missing_for({PROCESS_GROUP_ID, THIRD_PROCESS_GROUP_ID}))

        assert supervisor._descendants_still_within_grace_period() is True

        probed: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append(pid))

        assert supervisor._descendants_still_within_grace_period() is True
        assert probed == [OTHER_PROCESS_GROUP_ID]


class TestSignalAllGroups:
    def test_every_group_is_signalled(self, monkeypatch):
        """A shutdown reaches all the process groups, not just the first one."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=2)
        supervisor._processes = [_fake_process(PROCESS_GROUP_ID), _fake_process(OTHER_PROCESS_GROUP_ID, index=1)]
        sent: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: sent.append((pid, sent_signal)))

        signal_all_groups(supervisor._processes, signal.SIGTERM)

        assert sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (OTHER_PROCESS_GROUP_ID, signal.SIGTERM)]

    def test_a_vanished_group_does_not_abort_the_sweep_or_reorder_it(self, monkeypatch):
        """One vanished group must not stop the remaining groups from being signalled in order."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=4)
        supervisor._processes = [
            _fake_process(PROCESS_GROUP_ID),
            _fake_process(OTHER_PROCESS_GROUP_ID, index=1),
            _fake_process(THIRD_PROCESS_GROUP_ID, index=2),
            _fake_process(FOURTH_PROCESS_GROUP_ID, index=3),
        ]
        attempted: list[int] = []

        def killpg(process_group_id: int, sent_signal: int) -> None:
            attempted.append(process_group_id)
            if process_group_id == OTHER_PROCESS_GROUP_ID:
                raise ProcessLookupError()
            if process_group_id == THIRD_PROCESS_GROUP_ID:
                raise PermissionError()

        monkeypatch.setattr(os, "killpg", killpg)

        signal_all_groups(supervisor._processes, signal.SIGTERM)
        attempted_in_first_sweep = list(attempted)
        attempted.clear()
        signal_all_groups(supervisor._processes, signal.SIGTERM)

        assert attempted_in_first_sweep == [
            PROCESS_GROUP_ID,
            OTHER_PROCESS_GROUP_ID,
            THIRD_PROCESS_GROUP_ID,
            FOURTH_PROCESS_GROUP_ID,
        ]
        assert attempted == [
            PROCESS_GROUP_ID,
            THIRD_PROCESS_GROUP_ID,
            FOURTH_PROCESS_GROUP_ID,
        ]


@pytest.mark.usefixtures("restored_signal_state")
class TestRun:
    def test_a_supervision_that_never_shut_down_exits_zero(self, monkeypatch):
        """Without a recorded shutdown there is no failure to report."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        monkeypatch.setattr(supervisor, "_spawn_all", lambda: None)
        monkeypatch.setattr(supervisor, "_supervise", lambda received_signals: None)

        assert supervisor.run() == 0

    def test_the_recorded_shutdown_code_becomes_the_exit_code(self, monkeypatch):
        """Whatever the supervise loop settled on is what the container exits with."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(probe.supervisor, "_spawn_all", lambda: None)
        monkeypatch.setattr(
            probe.supervisor, "_supervise", lambda received_signals: probe.supervisor._start_shutdown(exit_code=7)
        )

        assert probe.supervisor.run() == 7

    def test_the_sigkill_sweep_runs_after_supervision_not_before(self, monkeypatch):
        """Sweeping before the loop would miss every group the loop itself created."""
        trace: list[str] = []
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._processes = [_fake_process(PROCESS_GROUP_ID)]
        monkeypatch.setattr(
            os, "killpg", lambda pid, sent_signal: trace.append(f"kill:{signal.Signals(sent_signal).name}")
        )
        monkeypatch.setattr(supervisor, "_spawn_all", lambda: trace.append("spawn"))
        monkeypatch.setattr(supervisor, "_supervise", lambda received_signals: trace.append("supervise"))

        supervisor.run()

        assert trace == ["spawn", "supervise", "kill:SIGKILL"]

    def test_a_crash_while_spawning_still_kills_every_group(self, monkeypatch):
        """A failure before the loop even starts must not skip the backstop sweep."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(probe.supervisor, "_spawn_all", _raise_runtime_error)

        with pytest.raises(RuntimeError):
            probe.supervisor.run()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]

    def test_a_crash_inside_the_loop_still_kills_every_group(self, monkeypatch):
        """An unexpected exception must not leave the subprocesses running forever."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(probe.supervisor, "_spawn_all", lambda: None)
        monkeypatch.setattr(probe.supervisor, "_supervise", _raise_runtime_error)

        with pytest.raises(RuntimeError):
            probe.supervisor.run()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]

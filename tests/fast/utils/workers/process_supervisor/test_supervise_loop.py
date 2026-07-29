from __future__ import annotations

import logging
import os
import signal
import time

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    EXPECTED_IDLE_WAIT_SECONDS,
    FOURTH_PROCESS_GROUP_ID,
    ORPHAN_PID,
    OTHER_CHILD_PID,
    OTHER_PROCESS_GROUP_ID,
    PROCESS_GROUP_ID,
    THIRD_PROCESS_GROUP_ID,
    _FakePopen,
    _killpg_missing_for,
    _killpg_raising,
    _raise_runtime_error,
    _reap_once,
    _shutting_down_supervisor,
    _supervisor_with_group,
    _WaitpidSpy,
)

import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.supervisor import (
    _WAKEUP_SAFETY_INTERVAL_SECONDS,
    ProcessSupervisor,
    _Child,
    _process_group_exists,
    _Shutdown,
)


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
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(CHILD_PID, 7 << 8), ChildProcessError()]))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 7

    def test_a_failure_anywhere_in_the_batch_beats_a_success(self, monkeypatch):
        """Reaping is unordered, so one failing rank in a batch decides the container's exit code."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {
            CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID)),
            OTHER_CHILD_PID: _Child(index=1, process=_FakePopen(pid=OTHER_CHILD_PID)),
        }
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
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        wait_results = iter([(ORPHAN_PID, 9 << 8), (CHILD_PID, 3 << 8), (0, 0)])
        monkeypatch.setattr(os, "waitpid", lambda pid, options: next(wait_results))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._shutdown.exit_code == 3

    def test_a_reaped_subprocess_stops_being_live_and_records_its_code(self, monkeypatch):
        """The loop terminates on an empty live set, so a reaped child must be removed from it."""
        probe = _supervisor_with_group(monkeypatch)
        child = _Child(index=0, process=_FakePopen(pid=CHILD_PID))
        probe.supervisor._live_children = {CHILD_PID: child}
        monkeypatch.setattr(os, "waitpid", _reap_once(CHILD_PID, 3 << 8))

        probe.supervisor._reap_exited_processes()

        assert probe.supervisor._live_children == {}
        assert child.process.returncode == 3

    def test_an_unexpected_wait_failure_is_not_mistaken_for_an_empty_child_table(self, monkeypatch):
        """Only "no children left" ends the loop quietly; any other OS error is a real problem."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([OSError("wait failed")]))

        with pytest.raises(OSError):
            supervisor._reap_exited_processes()

    def test_the_earliest_failing_exit_in_the_batch_is_the_one_reported(self, monkeypatch):
        """The batch keeps reap order, so the exit code must come from its front, not its back."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {
            CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID)),
            OTHER_CHILD_PID: _Child(index=1, process=_FakePopen(pid=OTHER_CHILD_PID)),
        }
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


class TestWaitTimeout:
    def test_an_idle_supervisor_waits_the_safety_interval(self):
        """A short idle wait would burn a core doing nothing for the whole run."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)

        assert _WAKEUP_SAFETY_INTERVAL_SECONDS == EXPECTED_IDLE_WAIT_SECONDS
        assert supervisor._wait_timeout() == EXPECTED_IDLE_WAIT_SECONDS

    def test_a_pending_kill_deadline_shortens_the_wait(self, monkeypatch):
        """The loop must wake up in time to escalate rather than sleeping past the deadline."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        frozen_now = time.monotonic()
        supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=frozen_now + 0.05)
        monkeypatch.setattr(time, "monotonic", lambda: frozen_now)

        assert supervisor._wait_timeout() == pytest.approx(0.05)

    def test_a_distant_kill_deadline_does_not_lengthen_the_wait(self, monkeypatch):
        """The safety interval stays an upper bound so orphan exits are noticed promptly."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        frozen_now = time.monotonic()
        supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=frozen_now + EXPECTED_IDLE_WAIT_SECONDS * 10)
        monkeypatch.setattr(time, "monotonic", lambda: frozen_now)

        assert supervisor._wait_timeout() == EXPECTED_IDLE_WAIT_SECONDS

    def test_an_expired_kill_deadline_does_not_wait_at_all(self):
        """Once the deadline has passed the loop must escalate on this iteration."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() - 1.0)

        assert supervisor._wait_timeout() == 0.0

    def test_the_wait_stops_being_zero_once_sigkill_has_been_sent(self):
        """A past deadline with the SIGKILL already sent must not spin the loop at full speed."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() - 1.0, sigkill_sent=True)

        assert supervisor._wait_timeout() == EXPECTED_IDLE_WAIT_SECONDS


class TestGracePeriodEscalation:
    def test_nothing_is_escalated_without_a_shutdown(self, monkeypatch):
        """Healthy subprocesses are never SIGKILLed."""
        probe = _supervisor_with_group(monkeypatch)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == []

    def test_nothing_is_escalated_before_the_deadline(self, monkeypatch):
        """A subprocess still inside its grace period is left to exit on its own."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() + 60.0)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == []

    def test_an_expired_deadline_sigkills_every_group(self, monkeypatch):
        """Once the grace period is over the remaining process groups are killed outright."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() - 1.0)

        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]
        assert probe.supervisor._shutdown.sigkill_sent is True

    def test_the_sigkill_is_sent_only_once(self, monkeypatch):
        """Later loop iterations must not keep re-killing groups that are already gone."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() - 1.0)

        probe.supervisor._escalate_if_grace_period_expired()
        probe.supervisor._escalate_if_grace_period_expired()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGKILL)]

    def test_reaching_the_deadline_exactly_is_already_expired(self, monkeypatch):
        """Waiting one more loop iteration at the deadline would overrun the pod's own deadline."""
        probe = _supervisor_with_group(monkeypatch)
        frozen_now = time.monotonic()
        probe.supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=frozen_now)
        monkeypatch.setattr(time, "monotonic", lambda: frozen_now)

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
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID]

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

    def test_only_the_surviving_groups_are_kept(self, monkeypatch):
        """Pruning must rewrite the list precisely rather than keeping or clearing all of it."""
        supervisor = _shutting_down_supervisor()
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID, OTHER_PROCESS_GROUP_ID, THIRD_PROCESS_GROUP_ID]
        monkeypatch.setattr(os, "killpg", _killpg_missing_for({PROCESS_GROUP_ID, THIRD_PROCESS_GROUP_ID}))

        assert supervisor._descendants_still_within_grace_period() is True
        assert supervisor._child_process_group_ids == [OTHER_PROCESS_GROUP_ID]


class TestSignallingChildProcessGroups:
    def test_every_group_is_signalled(self, monkeypatch):
        """A shutdown reaches all the process groups, not just the first one."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=2)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID, OTHER_PROCESS_GROUP_ID]
        sent: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: sent.append((pid, sent_signal)))

        supervisor._signal_child_process_groups(signal.SIGTERM)

        assert sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (OTHER_PROCESS_GROUP_ID, signal.SIGTERM)]

    def test_a_group_that_is_already_gone_is_forgotten(self, monkeypatch):
        """Dropping vanished groups is what stops a recycled pgid from being signalled later."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=2)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID, OTHER_PROCESS_GROUP_ID]
        monkeypatch.setattr(os, "killpg", _killpg_missing_for({PROCESS_GROUP_ID}))

        supervisor._signal_child_process_groups(signal.SIGTERM)

        assert supervisor._child_process_group_ids == [OTHER_PROCESS_GROUP_ID]

    def test_a_group_we_are_not_allowed_to_signal_is_kept(self, monkeypatch):
        """A group that exists but rejects the signal is still alive and must stay on the list."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
        monkeypatch.setattr(os, "killpg", _killpg_raising(PermissionError()))

        supervisor._signal_child_process_groups(signal.SIGTERM)

        assert supervisor._child_process_group_ids == [PROCESS_GROUP_ID]

    def test_a_mixed_list_is_rewritten_precisely_and_in_order(self, monkeypatch):
        """One vanished group must not abort the sweep or reorder the groups that remain."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=4)
        supervisor._child_process_group_ids = [
            PROCESS_GROUP_ID,
            OTHER_PROCESS_GROUP_ID,
            THIRD_PROCESS_GROUP_ID,
            FOURTH_PROCESS_GROUP_ID,
        ]
        attempted: list[int] = []

        def killpg(process_group_id: int, sent_signal: int) -> None:
            attempted.append(process_group_id)
            if process_group_id == OTHER_PROCESS_GROUP_ID:
                raise ProcessLookupError()
            if process_group_id == THIRD_PROCESS_GROUP_ID:
                raise PermissionError()

        monkeypatch.setattr(os, "killpg", killpg)

        supervisor._signal_child_process_groups(signal.SIGTERM)

        assert attempted == [
            PROCESS_GROUP_ID,
            OTHER_PROCESS_GROUP_ID,
            THIRD_PROCESS_GROUP_ID,
            FOURTH_PROCESS_GROUP_ID,
        ]
        assert supervisor._child_process_group_ids == [
            PROCESS_GROUP_ID,
            THIRD_PROCESS_GROUP_ID,
            FOURTH_PROCESS_GROUP_ID,
        ]

    def test_an_unexpected_kill_failure_is_not_swallowed(self, monkeypatch):
        """Only "already gone" and "not allowed" are expected; anything else is a real bug."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
        monkeypatch.setattr(os, "killpg", _killpg_raising(OSError("kill failed")))

        with pytest.raises(OSError):
            supervisor._signal_child_process_groups(signal.SIGTERM)


class TestProcessGroupExists:
    def test_the_group_of_the_running_test_exists(self):
        """The liveness probe agrees with reality for a group that is definitely alive."""
        assert _process_group_exists(os.getpgrp()) is True

    def test_a_missing_group_does_not_exist(self, monkeypatch):
        """A pgid whose last member has been reaped is reported as gone."""
        monkeypatch.setattr(os, "killpg", _killpg_raising(ProcessLookupError()))

        assert _process_group_exists(PROCESS_GROUP_ID) is False

    def test_a_group_we_may_not_signal_still_exists(self, monkeypatch):
        """Permission denied proves the group is alive rather than proving it is gone."""
        monkeypatch.setattr(os, "killpg", _killpg_raising(PermissionError()))

        assert _process_group_exists(PROCESS_GROUP_ID) is True

    def test_an_unexpected_probe_failure_is_not_read_as_alive(self, monkeypatch):
        """Reporting a group alive because the probe itself broke would hang the shutdown."""
        monkeypatch.setattr(os, "killpg", _killpg_raising(OSError("probe failed")))

        with pytest.raises(OSError):
            _process_group_exists(PROCESS_GROUP_ID)

    def test_the_probe_does_not_actually_signal_the_group(self, monkeypatch):
        """Probing with a real signal would terminate descendants that are still cleaning up."""
        probed: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append((pid, sent_signal)))

        _process_group_exists(PROCESS_GROUP_ID)

        assert probed == [(PROCESS_GROUP_ID, 0)]


@pytest.mark.usefixtures("restored_signal_state")
class TestRun:
    def test_a_supervision_that_never_shut_down_exits_zero(self, monkeypatch):
        """Without a recorded shutdown there is no failure to report."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        monkeypatch.setattr(supervisor, "_spawn_all", lambda: None)
        monkeypatch.setattr(supervisor, "_supervise", lambda channel: None)

        assert supervisor.run() == 0

    def test_the_recorded_shutdown_code_becomes_the_exit_code(self, monkeypatch):
        """Whatever the supervise loop settled on is what the container exits with."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(probe.supervisor, "_spawn_all", lambda: None)
        monkeypatch.setattr(
            probe.supervisor, "_supervise", lambda channel: probe.supervisor._start_shutdown(exit_code=7)
        )

        assert probe.supervisor.run() == 7

    def test_the_sigkill_sweep_runs_after_supervision_not_before(self, monkeypatch):
        """Sweeping before the loop would miss every group the loop itself created."""
        trace: list[str] = []
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
        monkeypatch.setattr(
            os, "killpg", lambda pid, sent_signal: trace.append(f"kill:{signal.Signals(sent_signal).name}")
        )
        monkeypatch.setattr(supervisor, "_spawn_all", lambda: trace.append("spawn"))
        monkeypatch.setattr(supervisor, "_supervise", lambda channel: trace.append("supervise"))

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

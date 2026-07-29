from __future__ import annotations

import os
import signal
import time

from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    GRACE_PERIOD_SECONDS,
    GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS,
    PROCESS_GROUP_ID,
    _FakePopen,
    _modes,
    _OneWakeupChannel,
    _reap_once,
    _recorded_signals,
    _ScriptedChannel,
    _supervisor_with_group,
    _WaitpidSpy,
    is_alive,
    wait_until,
)

from miles.utils.workers.process_supervisor.supervisor import _WAKEUP_SAFETY_INTERVAL_SECONDS, _Child


class TestSubprocessExit:
    def test_an_exit_already_pending_wins_over_a_signal_in_the_same_wakeup(self, monkeypatch):
        """The loop reaps before it handles signals, so an exit already pending keeps its code."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _reap_once(CHILD_PID, 7 << 8))

        probe.supervisor._supervise(_OneWakeupChannel(first_wakeup=[signal.SIGINT]))

        assert probe.supervisor._shutdown.exit_code == 7
        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (PROCESS_GROUP_ID, signal.SIGINT)]

    def test_propagates_the_exit_code_of_the_one_subprocess_that_exits(self, launch_supervisor):
        """The exit code of the rank that dies is what the container exits with."""
        run = launch_supervisor(
            num_subprocesses=3,
            child_args=["--mode", "exit", "--only-index", "1", "--exit-code", "7", "--wait-for-reports", "3"],
        )
        reports = run.wait_for_children(3)

        assert run.wait_for_exit() == 7
        assert _modes(reports) == {"0": "sleep", "1": "exit", "2": "sleep"}
        for index, report in reports.items():
            wait_until(lambda pid=report["pid"]: not is_alive(pid), message=f"subprocess {index} to be killed")

    def test_a_successful_exit_also_takes_down_the_others(self, launch_supervisor):
        """Exit code 0 is treated like any other exit: the remaining subprocesses are killed too."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "exit", "--only-index", "0", "--exit-code", "0", "--wait-for-reports", "2"],
        )
        reports = run.wait_for_children(2)

        assert run.wait_for_exit() == 0
        assert _modes(reports) == {"0": "exit", "1": "sleep"}
        wait_until(lambda: not is_alive(reports["1"]["pid"]), message="the surviving subprocess to be killed")

    def test_a_subprocess_killed_by_a_signal_maps_to_128_plus_the_signal(self, launch_supervisor):
        """A subprocess dying from SIGKILL surfaces as exit code 137, the shell convention."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "suicide", "--only-index", "0", "--wait-for-reports", "2"],
        )
        reports = run.wait_for_children(2)

        assert run.wait_for_exit() == 128 + signal.SIGKILL
        assert _modes(reports) == {"0": "suicide", "1": "sleep"}

    def test_grandchildren_die_with_their_subprocess(self, launch_supervisor):
        """Killing is per process group, so a process spawned by a subprocess is killed as well."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=[
                "--mode",
                "exit",
                "--only-index",
                "0",
                "--spawn-grandchild",
                "--exit-code",
                "3",
                "--wait-for-reports",
                "2",
            ],
        )
        reports = run.wait_for_children(2)
        grandchild_pid = reports["0"]["grandchild_pid"]

        assert run.wait_for_exit() == 3
        assert _modes(reports) == {"0": "exit", "1": "sleep"}
        wait_until(lambda: not is_alive(grandchild_pid), message="the grandchild to be killed")

    def test_a_grandchild_outliving_its_subprocess_still_gets_the_grace_period(self, launch_supervisor):
        """Descendants left behind by an exited subprocess get the grace period before the SIGKILL."""
        run = launch_supervisor(
            num_subprocesses=2,
            termination_grace_period_seconds=GRACE_PERIOD_SECONDS,
            child_args=[
                "--mode",
                "exit",
                "--only-index",
                "0",
                "--spawn-grandchild",
                "--stubborn-grandchild",
                "--exit-code",
                "3",
                "--wait-for-reports",
                "2",
            ],
        )
        reports = run.wait_for_children(2)
        grandchild_pid = reports["0"]["grandchild_pid"]

        assert run.wait_for_exit() == 3
        elapsed = time.monotonic() - float((run.report_dir / "exited-at-0").read_text())
        assert GRACE_PERIOD_SECONDS <= elapsed <= GRACE_PERIOD_SECONDS + GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS
        wait_until(lambda: not is_alive(grandchild_pid), message="the stubborn grandchild to be killed")


class TestSignalHandling:
    def test_sigterm_is_forwarded_to_every_subprocess(self, launch_supervisor):
        """SIGTERM sent to the supervisor reaches every subprocess rather than stopping at it."""
        run = launch_supervisor(num_subprocesses=2, child_args=["--mode", "record-signal"])
        run.wait_for_children(2)

        os.kill(run.process.pid, signal.SIGTERM)

        assert run.wait_for_exit() == 128 + signal.SIGTERM
        assert _recorded_signals(run) == {"0": signal.SIGTERM, "1": signal.SIGTERM}

    def test_sigint_is_forwarded_to_every_subprocess(self, launch_supervisor):
        """SIGINT is forwarded as SIGINT rather than translated to SIGTERM, and yields exit code 130."""
        run = launch_supervisor(num_subprocesses=2, child_args=["--mode", "record-signal"])
        run.wait_for_children(2)

        os.kill(run.process.pid, signal.SIGINT)

        assert run.wait_for_exit() == 128 + signal.SIGINT
        assert _recorded_signals(run) == {"0": signal.SIGINT, "1": signal.SIGINT}

    def test_a_subprocess_ignoring_sigterm_is_killed_after_the_grace_period(self, launch_supervisor):
        """A subprocess that ignores SIGTERM is SIGKILLed once the grace period expires."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "ignore-sigterm"],
            termination_grace_period_seconds=GRACE_PERIOD_SECONDS,
        )
        reports = run.wait_for_children(2)
        started_at = time.monotonic()

        os.kill(run.process.pid, signal.SIGTERM)

        assert run.wait_for_exit() == 128 + signal.SIGTERM
        elapsed = time.monotonic() - started_at
        assert GRACE_PERIOD_SECONDS <= elapsed <= GRACE_PERIOD_SECONDS + GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS
        for index, report in reports.items():
            wait_until(lambda pid=report["pid"]: not is_alive(pid), message=f"subprocess {index} to be killed")

    def test_the_same_signal_delivered_twice_is_forwarded_twice(self, monkeypatch):
        """Two SIGINTs in one batch are two real deliveries; deduplicating them would swallow one."""
        probe = _supervisor_with_group(monkeypatch)

        probe.supervisor._handle_signals([signal.SIGINT, signal.SIGINT])

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGINT), (PROCESS_GROUP_ID, signal.SIGINT)]

    def test_a_different_signal_after_the_first_is_forwarded_too(self, monkeypatch):
        """A SIGINT following a SIGTERM reaches the subprocesses rather than being swallowed."""
        probe = _supervisor_with_group(monkeypatch)

        probe.supervisor._shut_down_on_signal(signal.SIGTERM)
        first_deadline = probe.supervisor._shutdown.kill_deadline
        probe.supervisor._shut_down_on_signal(signal.SIGINT)

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (PROCESS_GROUP_ID, signal.SIGINT)]
        assert probe.supervisor._shutdown.exit_code == 128 + signal.SIGTERM
        assert probe.supervisor._shutdown.kill_deadline == first_deadline

    def test_an_exit_during_shutdown_does_not_broadcast_another_signal(self, monkeypatch):
        """Workers cleaning up after a SIGINT must not then be hit with a SIGTERM nobody sent."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        wait_results = iter([(CHILD_PID, 0), (0, 0)])
        monkeypatch.setattr(os, "waitpid", lambda pid, options: next(wait_results))

        probe.supervisor._shut_down_on_signal(signal.SIGINT)
        probe.supervisor._reap_exited_processes()

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGINT)]
        assert probe.supervisor._shutdown.exit_code == 128 + signal.SIGINT

    def test_signals_are_handled_in_the_order_the_channel_reports_them(self, monkeypatch):
        """A SIGTERM handled before a SIGINT fixes the exit code at 143 rather than 130."""
        probe = _supervisor_with_group(monkeypatch)

        probe.supervisor._handle_signals([signal.SIGTERM, signal.SIGCHLD, signal.SIGINT])

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (PROCESS_GROUP_ID, signal.SIGINT)]
        assert probe.supervisor._shutdown.exit_code == 128 + signal.SIGTERM

    def test_the_supervise_loop_does_not_reorder_a_batch_of_signals(self, monkeypatch):
        """The seam between the channel and the handler must preserve arrival order too."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(0, 0), (CHILD_PID, 0)]))

        probe.supervisor._supervise(_ScriptedChannel([[signal.SIGTERM, signal.SIGCHLD, signal.SIGINT]]))

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (PROCESS_GROUP_ID, signal.SIGINT)]
        assert probe.supervisor._shutdown.exit_code == 128 + signal.SIGTERM

    def test_the_loop_waits_for_the_timeout_it_computed(self, monkeypatch):
        """Waiting zero instead would keep a perfectly healthy supervisor spinning on a CPU."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(CHILD_PID, 0)]))
        channel = _ScriptedChannel([])

        probe.supervisor._supervise(channel)

        assert channel.timeouts == [_WAKEUP_SAFETY_INTERVAL_SECONDS]

    def test_a_later_signal_of_a_different_kind_is_forwarded_too(self, monkeypatch):
        """A SIGINT after a SIGTERM must still reach the subprocesses through the real loop."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(0, 0), (0, 0), (CHILD_PID, 0)]))

        probe.supervisor._supervise(_ScriptedChannel([[signal.SIGTERM], [signal.SIGINT]]))

        assert probe.sent == [(PROCESS_GROUP_ID, signal.SIGTERM), (PROCESS_GROUP_ID, signal.SIGINT)]
        assert probe.supervisor._shutdown.exit_code == 128 + signal.SIGTERM

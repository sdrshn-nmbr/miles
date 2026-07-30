from __future__ import annotations

import os
import signal
import time

from tests.fast.utils.workers.process_supervisor.utils import (
    GRACE_PERIOD_SECONDS,
    GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS,
    _modes,
    _recorded_signals,
    is_alive,
    wait_until,
)


class TestSubprocessExit:
    def test_propagates_the_exit_code_of_the_one_subprocess_that_exits(self, launch_supervisor):
        """The exit code of the rank that dies is what the container exits with."""
        run = launch_supervisor(
            num_subprocesses=3,
            child_args=[
                "--mode",
                "exit",
                "--only-index",
                "1",
                "--exit-code",
                "7",
                "--record-signal",
                "--wait-for-reports",
                "3",
            ],
        )
        reports = run.wait_for_children(3)

        assert run.wait_for_exit() == 7
        assert _modes(reports) == {"0": "sleep", "1": "exit", "2": "sleep"}
        wait_until(
            lambda: {path.name for path in run.report_dir.glob("signal-*")} >= {"signal-0", "signal-2"},
            message="the survivors to record the forwarded SIGTERM",
        )
        assert int((run.report_dir / "signal-0").read_text()) == signal.SIGTERM
        assert int((run.report_dir / "signal-2").read_text()) == signal.SIGTERM
        for index, report in reports.items():
            wait_until(lambda pid=report["pid"]: not is_alive(pid), message=f"subprocess {index} to be killed")

    def test_a_successful_exit_leaves_the_others_running(self, launch_supervisor):
        """A rank finishing cleanly is not a failure, so the rest of the batch keeps running without it."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "exit", "--only-index", "0", "--exit-code", "0", "--wait-for-reports", "2"],
        )
        reports = run.wait_for_children(2)
        wait_until(lambda: not is_alive(reports["0"]["pid"]), message="the exiting subprocess to be gone")

        time.sleep(2.5)

        assert run.process.poll() is None
        assert is_alive(reports["1"]["pid"])

    def test_a_subprocess_killed_by_a_signal_maps_to_128_plus_the_signal(self, launch_supervisor):
        """A subprocess dying from SIGKILL surfaces as exit code 137, the shell convention."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "suicide", "--only-index", "0", "--wait-for-reports", "2"],
        )
        reports = run.wait_for_children(2)

        assert run.wait_for_exit() == 128 + signal.SIGKILL
        assert _modes(reports) == {"0": "suicide", "1": "sleep"}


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

    def test_grandchildren_of_a_running_subprocess_die_with_its_group(self, launch_supervisor):
        """Forwarding is per process group, so a process spawned by a subprocess is taken down too."""
        run = launch_supervisor(num_subprocesses=1, child_args=["--mode", "sleep", "--spawn-grandchild"])
        reports = run.wait_for_children(1)
        grandchild_pid = reports["0"]["grandchild_pid"]

        os.kill(run.process.pid, signal.SIGTERM)

        assert run.wait_for_exit() == 128 + signal.SIGTERM
        wait_until(lambda: not is_alive(grandchild_pid), message="the grandchild to be killed")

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

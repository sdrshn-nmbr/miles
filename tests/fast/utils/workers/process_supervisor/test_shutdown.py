from __future__ import annotations

import os
import signal
import sys
import time

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    GRACE_PERIOD_SECONDS,
    GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS,
    SUPERVISOR_EXIT_TIMEOUT_SECONDS,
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


class TestAbandonedDescendants:
    def test_a_grandchild_of_the_only_subprocess_still_gets_the_whole_grace_period(self, launch_supervisor):
        """With no other subprocess left to wait for, nothing but our own deadline holds the SIGKILL back."""
        grace_period_seconds = 2.0
        run = launch_supervisor(
            num_subprocesses=1,
            termination_grace_period_seconds=grace_period_seconds,
            child_args=[
                "--mode",
                "exit",
                "--spawn-grandchild",
                "--stubborn-grandchild",
                "--exit-code",
                "3",
                "--wait-for-reports",
                "1",
            ],
        )
        reports = run.wait_for_children(1)
        grandchild_pid = reports["0"]["grandchild_pid"]

        assert run.wait_for_exit() == 3
        elapsed = time.monotonic() - float((run.report_dir / "exited-at-0").read_text())
        assert grace_period_seconds <= elapsed <= grace_period_seconds + GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS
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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG only exists on Linux")
class TestSupervisorKilled:
    def test_a_sigkilled_supervisor_takes_every_subprocess_down_with_it(self, launch_supervisor):
        """A SIGKILL leaves no chance to clean up, so the kernel has to kill the ranks for us."""
        run = launch_supervisor(num_subprocesses=2, child_args=["--mode", "sleep"])
        reports = run.wait_for_children(2)

        run.process.kill()
        run.process.wait(timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS)

        for index, report in reports.items():
            wait_until(
                lambda pid=report["pid"]: not is_alive(pid),
                message=f"subprocess {index} to die with the supervisor",
            )

    def test_a_sigkilled_supervisor_does_not_wait_for_the_grace_period(self, launch_supervisor):
        """The kernel kills the ranks at once; nothing is left running to honour a grace period."""
        run = launch_supervisor(
            num_subprocesses=1,
            child_args=["--mode", "sleep"],
            termination_grace_period_seconds=SUPERVISOR_EXIT_TIMEOUT_SECONDS,
        )
        reports = run.wait_for_children(1)
        started_at = time.monotonic()

        run.process.kill()
        run.process.wait(timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS)
        wait_until(lambda: not is_alive(reports["0"]["pid"]), message="the single subprocess to die")

        assert time.monotonic() - started_at < SUPERVISOR_EXIT_TIMEOUT_SECONDS

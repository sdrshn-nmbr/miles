from __future__ import annotations

import signal

import pytest

from miles.utils.workers.process_supervisor.supervisor import _exit_code_from_wait_result, _first_failing_exit_code


class TestExitCodeFromWaitResult:
    def test_a_normal_exit_keeps_its_code(self):
        """Popen reports a normal exit as the exit code itself."""
        assert _exit_code_from_wait_result(7) == 7

    def test_a_successful_exit_stays_zero(self):
        """Zero must not be mistaken for a signalled death."""
        assert _exit_code_from_wait_result(0) == 0

    def test_the_highest_exit_code_is_left_alone(self):
        """Exit code 255 is the top of the range and must not be translated."""
        assert _exit_code_from_wait_result(255) == 255

    @pytest.mark.parametrize("signum", [signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGABRT])
    def test_a_signalled_exit_becomes_128_plus_that_signal(self, signum):
        """Popen reports a signalled death as a negative signal number, which no shell understands."""
        assert _exit_code_from_wait_result(-int(signum)) == 128 + signum


class TestFirstFailingExitCode:
    def test_a_single_exit_is_reported_as_is(self):
        """One finished subprocess reports its own exit code."""
        assert _first_failing_exit_code([0]) == 0

    def test_a_failure_wins_over_a_success_seen_in_the_same_poll(self):
        """One poll can see several exits at once, and a failing code is preferred over a zero."""
        assert _first_failing_exit_code([0, 7, 0]) == 7

    def test_the_earliest_failure_wins_over_a_later_one(self):
        """Among several failures the first one seen is the one reported."""
        assert _first_failing_exit_code([0, 7, 9]) == 7

    def test_a_failure_in_first_position_is_not_skipped(self):
        """The search starts at the first element rather than assuming it is a success."""
        assert _first_failing_exit_code([7, 9]) == 7

    def test_the_highest_exit_code_is_reported_unchanged(self):
        """Exit code 255 must not be masked down into the low seven bits."""
        assert _first_failing_exit_code([0, 255]) == 255

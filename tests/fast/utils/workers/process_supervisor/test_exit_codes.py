from __future__ import annotations

import signal

import pytest

from miles.utils.workers.process_supervisor.supervisor import _exit_code_from_wait_status, _first_failing_exit_code


class TestExitCodeFromWaitStatus:
    def test_a_normal_exit_keeps_its_code(self):
        """A wait status for a normal exit decodes to the exit code itself."""
        assert _exit_code_from_wait_status(7 << 8) == 7

    def test_a_signalled_exit_becomes_128_plus_the_signal(self):
        """A wait status for a signalled death decodes to the shell's 128+signal convention."""
        assert _exit_code_from_wait_status(int(signal.SIGKILL)) == 128 + signal.SIGKILL

    def test_a_successful_exit_decodes_to_zero(self):
        """A zero wait status must not be mistaken for a signalled death."""
        assert _exit_code_from_wait_status(0) == 0

    def test_the_highest_exit_code_survives_the_shift(self):
        """Exit code 255 is the top of the range and must not overflow into the signal bits."""
        assert _exit_code_from_wait_status(255 << 8) == 255

    @pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGABRT])
    def test_every_fatal_signal_maps_to_its_own_number(self, signum):
        """The decoder reads the signal out of the status instead of assuming SIGKILL."""
        assert _exit_code_from_wait_status(int(signum)) == 128 + signum

    def test_the_core_dump_flag_is_not_counted_as_part_of_the_signal(self):
        """A dumping child sets an extra bit that must not be added to the exit code."""
        assert _exit_code_from_wait_status(int(signal.SIGABRT) | 0x80) == 128 + signal.SIGABRT


class TestFirstFailingExitCode:
    def test_a_single_exit_is_reported_as_is(self):
        """One reaped subprocess reports its own exit code."""
        assert _first_failing_exit_code([0]) == 0

    def test_a_failure_wins_over_a_success_reaped_in_the_same_batch(self):
        """waitpid does not order simultaneous exits, so a failing code is preferred over a zero."""
        assert _first_failing_exit_code([0, 7, 0]) == 7

    def test_the_earliest_failure_wins_over_a_later_one(self):
        """Among several failures the first one reaped is the one reported."""
        assert _first_failing_exit_code([0, 7, 9]) == 7

    def test_a_failure_in_first_position_is_not_skipped(self):
        """The search starts at the first element rather than assuming it is a success."""
        assert _first_failing_exit_code([7, 9]) == 7

    def test_the_highest_exit_code_is_reported_unchanged(self):
        """Exit code 255 must not be masked down into the low seven bits."""
        assert _first_failing_exit_code([0, 255]) == 255

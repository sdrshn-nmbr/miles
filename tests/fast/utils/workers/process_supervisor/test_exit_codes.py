from __future__ import annotations

import signal

import pytest
from tests.fast.utils.workers.process_supervisor.utils import _failure, _run_result

from miles.utils.workers.process_supervisor.supervisor import _exit_code_from_result, _exit_code_from_wait_result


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


class TestExitCodeFromResult:
    def test_a_run_without_failures_is_a_success(self):
        """A batch where every rank exited zero produces no failures at all."""
        assert _exit_code_from_result(_run_result()) == 0

    def test_the_earliest_failure_decides(self):
        """The rank that died first is the cause; everything after it is a consequence."""
        failures = {
            0: _failure(exitcode=9, timestamp=20),
            1: _failure(local_rank=1, exitcode=7, timestamp=10),
        }
        assert _exit_code_from_result(_run_result(failures)) == 7

    def test_a_real_exit_code_beats_a_signal_death_in_the_same_second(self):
        """Timestamps have second resolution, so the SIGTERMed peers often tie with the real cause."""
        failures = {
            0: _failure(exitcode=-int(signal.SIGTERM), timestamp=10),
            1: _failure(local_rank=1, exitcode=7, timestamp=10),
        }
        assert _exit_code_from_result(_run_result(failures)) == 7

    def test_a_signalled_earliest_failure_maps_to_128_plus_the_signal(self):
        """A rank dying of SIGKILL surfaces as 137, the shell convention."""
        failures = {0: _failure(exitcode=-int(signal.SIGKILL), timestamp=10)}
        assert _exit_code_from_result(_run_result(failures)) == 128 + signal.SIGKILL

    def test_the_highest_exit_code_is_reported_unchanged(self):
        """Exit code 255 must not be masked down into the low seven bits."""
        failures = {0: _failure(exitcode=255, timestamp=10)}
        assert _exit_code_from_result(_run_result(failures)) == 255

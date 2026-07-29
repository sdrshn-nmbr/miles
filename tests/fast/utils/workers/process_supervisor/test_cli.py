from __future__ import annotations

import sys
import time

import pytest

from miles.utils.workers.process_supervisor.cli import main
from tests.fast.utils.workers.process_supervisor.utils import DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS, RECORDED_SUPERVISOR_EXIT_CODE, _supervisor_with_group, _record_supervisor


@pytest.mark.usefixtures("unconfigured_root_logging")
class TestArgumentValidation:
    def test_a_missing_separator_is_rejected(self):
        """The supervised command must be introduced by '--'."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", "2", "sleep", "1"])

        assert exc_info.value.code == 2

    def test_an_empty_command_is_rejected(self):
        """A '--' with nothing after it is an error rather than a supervisor with nothing to run."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", "2", "--"])

        assert exc_info.value.code == 2

    @pytest.mark.parametrize("count", ["0", "-1", "-8"])
    def test_a_non_positive_subprocess_count_is_rejected(self, count):
        """Supervising zero or fewer subprocesses is meaningless and is rejected up front."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", count, "--", "sleep", "1"])

        assert exc_info.value.code == 2

    @pytest.mark.parametrize("grace_period", ["inf", "-inf", "nan"])
    def test_a_non_finite_grace_period_is_rejected(self, grace_period):
        """A non-finite deadline would either disable the SIGKILL escalation or never compare true."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", "1", "--termination-grace-period-seconds", grace_period, "--", "sleep", "1"])

        assert exc_info.value.code == 2

    @pytest.mark.parametrize("grace_period", ["-1", "-0.001", "-3600"])
    def test_a_negative_grace_period_is_rejected(self, grace_period):
        """A negative grace period is a typo rather than a request to SIGKILL immediately."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", "1", "--termination-grace-period-seconds", grace_period, "--", "sleep", "1"])

        assert exc_info.value.code == 2

    def test_a_missing_subprocess_count_is_rejected(self):
        """There is no sensible default for how many ranks the pod holds."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--", "sleep", "1"])

        assert exc_info.value.code == 2

    def test_a_non_numeric_subprocess_count_is_rejected(self):
        """A count that is not an integer fails at parse time rather than at spawn time."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--num-subprocesses", "two", "--", "sleep", "1"])

        assert exc_info.value.code == 2

    def test_a_zero_grace_period_is_accepted(self, monkeypatch):
        """Escalating immediately is a legitimate request, unlike a negative period."""
        created = _record_supervisor(monkeypatch)

        main(["--num-subprocesses", "1", "--termination-grace-period-seconds", "0", "--", "sleep", "1"])

        assert created[0]["termination_grace_period_seconds"] == 0.0


@pytest.mark.usefixtures("unconfigured_root_logging")
class TestMain:
    def test_the_parsed_arguments_reach_the_supervisor_and_its_code_is_returned(self, monkeypatch):
        """main is a thin wrapper: it parses, constructs, and propagates the exit code."""
        created = _record_supervisor(monkeypatch)

        exit_code = main(["--num-subprocesses", "2", "--termination-grace-period-seconds", "1.5", "--", "sleep", "1"])

        assert exit_code == RECORDED_SUPERVISOR_EXIT_CODE
        assert created == [
            {"command": ["sleep", "1"], "num_subprocesses": 2, "termination_grace_period_seconds": 1.5}
        ]

    def test_a_separator_inside_the_supervised_command_is_left_alone(self, monkeypatch):
        """Only the first '--' splits, so the supervised command may contain its own."""
        created = _record_supervisor(monkeypatch)

        main(["--num-subprocesses", "1", "--", "bash", "-c", "--", "payload"])

        assert created[0]["command"] == ["bash", "-c", "--", "payload"]

    def test_the_grace_period_defaults_when_the_flag_is_absent(self, monkeypatch):
        """The default must stay in step with the Kubernetes termination grace period."""
        created = _record_supervisor(monkeypatch)

        main(["--num-subprocesses", "1", "--", "sleep", "1"])

        assert created[0]["termination_grace_period_seconds"] == DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS

    def test_the_process_arguments_are_used_when_no_argv_is_given(self, monkeypatch):
        """The container entrypoint calls main with no arguments at all."""
        created = _record_supervisor(monkeypatch)
        monkeypatch.setattr(sys, "argv", ["process_supervisor", "--num-subprocesses", "1", "--", "sleep", "1"])

        main()

        assert created[0]["command"] == ["sleep", "1"]

    def test_an_explicitly_empty_argv_is_not_confused_with_no_argv(self, monkeypatch):
        """Falling back to sys.argv here would make main run whatever the caller was invoked with."""
        monkeypatch.setattr(sys, "argv", ["process_supervisor", "--num-subprocesses", "1", "--", "sleep", "1"])

        with pytest.raises(SystemExit) as exc_info:
            main([])

        assert exc_info.value.code == 2

    def test_the_constructor_default_grace_period_matches_the_documented_one(self, monkeypatch):
        """Callers that build the supervisor directly must get the same default as the CLI."""
        probe = _supervisor_with_group(monkeypatch)
        frozen_now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: frozen_now)

        probe.supervisor._start_shutdown(exit_code=0)

        assert probe.supervisor._shutdown.kill_deadline == frozen_now + DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS

from __future__ import annotations

import logging
import time

from tests.fast.utils.workers.process_supervisor.process_supervisor_child import (
    ENV_MARKER_VAR,
    STDERR_MARKER,
    STDOUT_MARKER,
)
from tests.fast.utils.workers.process_supervisor.utils import (
    DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS,
    DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR,
    REPO_ROOT,
    SUPERVISOR_EXIT_TIMEOUT_SECONDS,
    _marker_indices,
    _record_supervisor,
)

from miles.utils.workers.process_supervisor.cli import main
from miles.utils.workers.process_supervisor.supervisor import (
    _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    SUBPROCESS_INDEX_ENV_VAR,
)


class TestSubprocessLaunching:
    def test_every_subprocess_gets_its_own_index_and_session(self, launch_supervisor):
        """Every index in 0..N-1 shows up exactly once, on a distinct pid that leads its own session."""
        run = launch_supervisor(num_subprocesses=3, child_args=["--mode", "sleep"])

        reports = run.wait_for_children(3)

        assert sorted(reports) == ["0", "1", "2"]
        assert len({report["pid"] for report in reports.values()}) == 3
        assert all(report["process_group_id"] == report["pid"] for report in reports.values())
        assert all(report["session_id"] == report["pid"] for report in reports.values())

    def test_the_external_contract_stays_where_consumers_expect_it(self):
        """Both values are part of the pod contract, so drifting from them is a breaking change."""
        assert SUBPROCESS_INDEX_ENV_VAR == DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR
        assert _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS == DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS

    def test_an_index_inherited_from_the_parent_is_overwritten(self, launch_supervisor):
        """A stale index left in the pod environment must not leak into any subprocess."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "sleep"],
            extra_env={DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR: "poison"},
        )

        reports = run.wait_for_children(2)

        assert sorted(reports) == ["0", "1"]

    def test_both_standard_streams_are_inherited_by_every_subprocess(self, launch_supervisor):
        """Container logs come from the subprocesses, so neither stream may be redirected away."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "exit", "--emit-stream-markers", "--wait-for-reports", "2"],
            capture_output=True,
        )

        stdout, stderr = run.process.communicate(timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS)

        assert sorted(_marker_indices(stdout, STDOUT_MARKER)) == ["0", "1"]
        assert sorted(_marker_indices(stderr, STDERR_MARKER)) == ["0", "1"]

    def test_a_single_subprocess_is_supervised_like_any_other_count(self, launch_supervisor):
        """The degenerate one-rank-per-pod case still spawns, supervises and propagates."""
        run = launch_supervisor(
            num_subprocesses=1,
            child_args=["--mode", "exit", "--exit-code", "5"],
        )

        assert run.wait_for_exit() == 5
        assert sorted(run.reports()) == ["0"]

    def test_the_supervisor_environment_reaches_every_subprocess(self, launch_supervisor):
        """The index var is added to the inherited environment rather than replacing it."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=["--mode", "sleep"],
            extra_env={ENV_MARKER_VAR: "inherited"},
        )

        reports = run.wait_for_children(2)

        assert [report["env_marker"] for report in reports.values()] == ["inherited", "inherited"]

    def test_keeps_running_while_every_subprocess_is_alive(self, launch_supervisor):
        """The supervisor does not exit on its own as long as no subprocess has exited."""
        run = launch_supervisor(num_subprocesses=2, child_args=["--mode", "sleep"])
        run.wait_for_children(2)

        time.sleep(0.5)

        assert run.process.poll() is None

    def test_a_command_that_cannot_be_spawned_at_all_exits_nonzero(self, launch_supervisor):
        """A typo in the entrypoint must fail the pod immediately rather than hang it."""
        run = launch_supervisor(
            num_subprocesses=2,
            child_args=[],
            command=[str(REPO_ROOT / "definitely-not-an-executable")],
        )

        assert run.wait_for_exit() == 1
        assert run.reports() == {}

    def test_the_container_log_is_configured_to_be_readable(self, monkeypatch):
        """These lines are interleaved with every rank's own output, so they must stay identifiable."""
        configured: list[dict] = []
        monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: configured.append(kwargs))
        _record_supervisor(monkeypatch)

        main(["--num-subprocesses", "1", "--", "sleep", "1"])

        assert [kwargs["level"] for kwargs in configured] == [logging.INFO]
        assert all(part in configured[0]["format"] for part in ("%(asctime)s", "process_supervisor", "%(levelname)s"))

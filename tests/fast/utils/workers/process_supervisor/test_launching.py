from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import time

import pytest
from tests.fast.utils.workers.process_supervisor.process_supervisor_child import (
    ENV_MARKER_VAR,
    STDERR_MARKER,
    STDOUT_MARKER,
)
from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_PID,
    DOCUMENTATION_PATH,
    DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS,
    DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR,
    PARTIAL_SPAWN_SCRIPT,
    PROCESS_GROUP_ID,
    REPO_ROOT,
    SUPERVISOR_EXIT_TIMEOUT_SECONDS,
    _FakePopen,
    _marker_indices,
    _raise_os_error,
    _raise_runtime_error,
    _record_supervisor,
    _repo_environment,
    _spawn_distinct_fakes,
    _spawn_once_then_fail,
    _supervisor_with_group,
    _WaitpidSpy,
    is_alive,
    signal_process_group,
)

import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.cli import main
from miles.utils.workers.process_supervisor.supervisor import (
    _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    SUBPROCESS_INDEX_ENV_VAR,
    ProcessSupervisor,
    _Child,
    _Shutdown,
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

    def test_the_external_contract_matches_what_the_documentation_promises(self):
        """Consumers read these two values out of the docs, so drifting from them is a breaking change."""
        documentation = DOCUMENTATION_PATH.read_text()

        assert SUBPROCESS_INDEX_ENV_VAR == DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR
        assert _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS == DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS
        assert re.search(rf"\b{DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR}\b", documentation)
        assert re.search(
            rf"--termination-grace-period-seconds {int(DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS)}\b", documentation
        )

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

    def test_a_spawn_failure_shuts_down_the_subprocesses_already_started(self, monkeypatch):
        """When a later spawn fails, the copies already running are signalled and the run is marked failed."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=3)
        monkeypatch.setattr(subprocess, "Popen", _spawn_once_then_fail())
        signalled: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: signalled.append((pid, sent_signal)))

        supervisor._spawn_all()

        assert supervisor._shutdown is not None
        assert supervisor._shutdown.exit_code == 1
        assert signalled == [(PROCESS_GROUP_ID, signal.SIGTERM)]

    def test_a_spawn_failure_stops_the_remaining_spawns(self, monkeypatch):
        """Spawning the rest of the ranks after a failure would leave processes nobody shuts down."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=3)
        attempts = _spawn_once_then_fail()
        monkeypatch.setattr(subprocess, "Popen", attempts)
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: None)

        supervisor._spawn_all()

        assert attempts.calls == 2

    def test_a_spawn_failure_that_is_not_an_os_error_is_not_swallowed(self, monkeypatch):
        """A programming error must surface as a crash rather than as a plain exit code 1."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(subprocess, "Popen", _raise_runtime_error)

        with pytest.raises(RuntimeError):
            probe.supervisor._spawn_all()

        assert probe.supervisor._shutdown is None

    def test_a_partial_spawn_failure_terminates_the_live_subprocess_and_exits_one(self, tmp_path):
        """The whole run() lifecycle, not just _spawn_all, must clean up after a partial spawn."""
        pid_path = tmp_path / "live-child-pid"

        try:
            completed = subprocess.run(
                [sys.executable, str(PARTIAL_SPAWN_SCRIPT), str(pid_path)],
                cwd=REPO_ROOT,
                env=_repo_environment(),
                timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS,
            )

            assert completed.returncode == 1
            assert not is_alive(int(pid_path.read_text()))
        finally:
            if pid_path.exists():
                signal_process_group(int(pid_path.read_text()), signal.SIGKILL)

    def test_each_subprocess_is_recorded_and_logged_under_its_own_index(self, monkeypatch, caplog):
        """Every rank keeps the index it was spawned with, and says so in the log."""
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=3)
        monkeypatch.setattr(subprocess, "Popen", _spawn_distinct_fakes())

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            supervisor._spawn_all()

        assert [child.index for child in supervisor._live_children.values()] == [0, 1, 2]
        expected_lines = [
            f"Spawned subprocess index={child.index} pid={child.process.pid}"
            for child in supervisor._live_children.values()
        ]
        assert [line in caplog.text for line in expected_lines] == [True] * 3

    def test_the_exit_log_names_the_index_of_the_subprocess_that_died(self, monkeypatch, caplog):
        """An operator reads this line to find out which rank went down first."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=2, process=_FakePopen(pid=CHILD_PID))}
        monkeypatch.setattr(os, "waitpid", _WaitpidSpy([(CHILD_PID, 7 << 8)]))

        with caplog.at_level(logging.WARNING, logger=supervisor_module.__name__):
            probe.supervisor._reap_exited_processes()

        assert f"index=2 pid={CHILD_PID} exited with 7" in caplog.text

    def test_the_container_log_is_configured_to_be_readable(self, monkeypatch):
        """These lines are interleaved with every rank's own output, so they must stay identifiable."""
        configured: list[dict] = []
        monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: configured.append(kwargs))
        _record_supervisor(monkeypatch)

        main(["--num-subprocesses", "1", "--", "sleep", "1"])

        assert [kwargs["level"] for kwargs in configured] == [logging.INFO]
        assert all(part in configured[0]["format"] for part in ("%(asctime)s", "process_supervisor", "%(levelname)s"))

    def test_a_spawn_failure_is_logged_with_its_traceback(self, monkeypatch, caplog):
        """The container log is the only place an operator sees why the command would not start."""
        probe = _supervisor_with_group(monkeypatch)
        monkeypatch.setattr(subprocess, "Popen", _raise_os_error)

        with caplog.at_level(logging.ERROR, logger=supervisor_module.__name__):
            probe.supervisor._spawn_all()

        assert "Cannot spawn subprocess index=0" in caplog.text
        assert "Traceback (most recent call last)" in caplog.text

    def test_the_shutdown_path_is_narrated_in_the_log(self, monkeypatch, caplog):
        """An operator reconstructs why a pod died from the forwarded signal and the escalation."""
        probe = _supervisor_with_group(monkeypatch)
        probe.supervisor._live_children = {CHILD_PID: _Child(index=0, process=_FakePopen(pid=CHILD_PID))}
        probe.supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() - 1.0)

        with caplog.at_level(logging.INFO, logger=supervisor_module.__name__):
            probe.supervisor._handle_signals([signal.SIGTERM])
            probe.supervisor._escalate_if_grace_period_expired()

        assert "Received SIGTERM" in caplog.text
        assert "Grace period expired with 1 subprocesses alive" in caplog.text

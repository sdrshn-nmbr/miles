from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import miles.utils.workers.process_supervisor.cli as cli_module
import miles.utils.workers.process_supervisor.supervisor as supervisor_module
from miles.utils.workers.process_supervisor.cli import main
from miles.utils.workers.process_supervisor.signal_channel import _signal_channel
from miles.utils.workers.process_supervisor.supervisor import (
    _DEFAULT_TERMINATION_GRACE_PERIOD_SECONDS,
    _WAKEUP_SAFETY_INTERVAL_SECONDS,
    SUBPROCESS_INDEX_ENV_VAR,
    ProcessSupervisor,
    _Child,
    _exit_code_from_wait_status,
    _first_failing_exit_code,
    _process_group_exists,
    _Shutdown,
)
from tests.fast.utils.workers.process_supervisor_child import ENV_MARKER_VAR, STDERR_MARKER, STDOUT_MARKER

REPO_ROOT = Path(__file__).resolve().parents[4]
CHILD_SCRIPT = Path(__file__).resolve().with_name("process_supervisor_child.py")
SUPERVISOR_EXIT_TIMEOUT_SECONDS = 30.0
SUPERVISOR_SHUTDOWN_TIMEOUT_SECONDS = 10.0
GRACE_PERIOD_SECONDS = 0.5
GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS = 3.0
DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"
DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS = 30.0
DOCUMENTATION_PATH = REPO_ROOT / "docs" / "developer" / "process-supervisor.md"
MINIMUM_WAKEUP_DRAIN_SIZE = 4096
EXPECTED_IDLE_WAIT_SECONDS = 60.0
PARTIAL_SPAWN_SCRIPT = Path(__file__).resolve().with_name("process_supervisor_partial_spawn.py")
PROCESS_GROUP_ID = 4001
CHILD_PID = 4002
OTHER_PROCESS_GROUP_ID = 4003
THIRD_PROCESS_GROUP_ID = 4005
FOURTH_PROCESS_GROUP_ID = 4006
OTHER_CHILD_PID = 4004
ORPHAN_PID = 4242
RECORDED_SUPERVISOR_EXIT_CODE = 17


@dataclass
class SupervisorRun:
    process: subprocess.Popen
    report_dir: Path
    captured_output: subprocess.CompletedProcess | None = None

    def wait_for_children(self, count: int) -> dict[str, dict]:
        wait_until(lambda: len(self.reports()) == count, message=f"{count} children to report in")
        return self.reports()

    def reports(self) -> dict[str, dict]:
        reports = {}
        for path in sorted(self.report_dir.glob("child-*.json")):
            reports[path.stem.removeprefix("child-")] = json.loads(path.read_text())
        return reports

    def wait_for_exit(self) -> int:
        return self.process.wait(timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS)


@pytest.fixture
def launch_supervisor(tmp_path: Path) -> Iterator[Callable[..., SupervisorRun]]:
    runs: list[SupervisorRun] = []

    def launch(
        *,
        num_subprocesses: int,
        child_args: list[str],
        termination_grace_period_seconds: float = 5.0,
        command: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> SupervisorRun:
        supervised = command or [sys.executable, str(CHILD_SCRIPT), "--report-dir", str(tmp_path), *child_args]
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "miles.utils.workers.process_supervisor",
                "--num-subprocesses",
                str(num_subprocesses),
                "--termination-grace-period-seconds",
                str(termination_grace_period_seconds),
                "--",
                *supervised,
            ],
            cwd=REPO_ROOT,
            env={**_repo_environment(), **(extra_env or {})},
            start_new_session=True,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=True,
        )
        run = SupervisorRun(process=process, report_dir=tmp_path)
        runs.append(run)
        return run

    yield launch

    for run in runs:
        signal_process_group(run.process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            run.process.wait(timeout=SUPERVISOR_SHUTDOWN_TIMEOUT_SECONDS)

        signal_process_group(run.process.pid, signal.SIGKILL)
        for report in run.reports().values():
            signal_process_group(report["pid"], signal.SIGKILL)
            if "grandchild_pid" in report:
                kill_process(report["grandchild_pid"])
        run.process.wait(timeout=SUPERVISOR_EXIT_TIMEOUT_SECONDS)
        for stream in (run.process.stdout, run.process.stderr):
            if stream is not None and not stream.closed:
                stream.close()


@pytest.fixture
def unconfigured_root_logging(monkeypatch) -> None:
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: None)


@pytest.fixture
def restored_signal_state() -> Iterator[None]:
    watched = (signal.SIGURG, signal.SIGWINCH, signal.SIGTERM, signal.SIGINT, signal.SIGCHLD)
    previous_handlers = {signum: signal.getsignal(signum) for signum in watched}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    previous_wakeup_fd = _current_wakeup_fd()

    yield

    for signum, previous_handler in previous_handlers.items():
        signal.signal(signum, previous_handler)
    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    with contextlib.suppress(OSError, ValueError):
        signal.set_wakeup_fd(previous_wakeup_fd)


def _repo_environment() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    }


def wait_until(predicate: Callable[[], bool], *, message: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)

    raise AssertionError(f"Timed out after {timeout}s waiting for {message}")


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not is_zombie(pid)


def is_zombie(pid: int) -> bool:
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.parent.parent.is_dir():
        try:
            return "State:\tZ" in proc_status.read_text()
        except FileNotFoundError:
            return False

    listing = subprocess.run(["ps", "-o", "state=", "-p", str(pid)], capture_output=True, text=True)
    return listing.stdout.strip().startswith("Z")


def signal_process_group(pid: int, sent_signal: signal.Signals) -> None:
    try:
        os.killpg(pid, sent_signal)
    except (ProcessLookupError, PermissionError):
        pass


def kill_process(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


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


@pytest.mark.usefixtures("restored_signal_state")
class TestSignalChannel:
    def test_handler_order_is_preserved_rather_than_sorted_by_number(self):
        """A signal handled later must stay later even when its number is lower."""
        assert signal.SIGWINCH > signal.SIGURG

        with _signal_channel((signal.SIGURG,)) as channel:
            channel.note(signal.SIGWINCH, None)
            channel.note(signal.SIGURG, None)
            received = channel.wait(0.0)

        assert received == [signal.SIGWINCH, signal.SIGURG]

    def test_a_real_signal_reaches_the_channel(self):
        """The handler is actually installed, not just callable by hand."""
        with _signal_channel((signal.SIGURG,)) as channel:
            os.kill(os.getpid(), signal.SIGURG)

            assert channel.wait(0.0) == [signal.SIGURG]

    def test_the_signals_stay_blocked_through_every_step_of_setup(self, monkeypatch):
        """Blocking across setup is what stops a signal arriving mid-setup from being lost."""
        original_set_wakeup_fd = signal.set_wakeup_fd
        original_signal = signal.signal
        blocked_during_setup: list[bool] = []

        def record() -> None:
            blocked_during_setup.append(
                {signal.SIGURG, signal.SIGWINCH} <= signal.pthread_sigmask(signal.SIG_BLOCK, [])
            )

        def record_then_arm(fd: int) -> int:
            record()
            return original_set_wakeup_fd(fd)

        def record_then_install(signum, handler):
            record()
            return original_signal(signum, handler)

        def record_then_open() -> tuple[int, int]:
            record()
            return original_pipe()

        def record_then_set_blocking(fd: int, blocking: bool) -> None:
            record()
            original_set_blocking(fd, blocking)

        original_pipe = os.pipe
        original_set_blocking = os.set_blocking
        monkeypatch.setattr(os, "pipe", record_then_open)
        monkeypatch.setattr(os, "set_blocking", record_then_set_blocking)
        monkeypatch.setattr(signal, "set_wakeup_fd", record_then_arm)
        monkeypatch.setattr(signal, "signal", record_then_install)

        with _signal_channel((signal.SIGURG, signal.SIGWINCH)):
            blocked_at_each_setup_step = list(blocked_during_setup)

        assert blocked_at_each_setup_step == [True] * 6

    def test_a_signal_the_caller_had_blocked_stays_blocked_during_setup(self, monkeypatch):
        """Setup must add to the caller's mask, not replace it, or their blocked signal escapes mid-setup."""
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGWINCH])
        original_set_wakeup_fd = signal.set_wakeup_fd
        blocked_during_setup: list[bool] = []

        def record_then_arm(fd: int) -> int:
            blocked_during_setup.append(signal.SIGWINCH in signal.pthread_sigmask(signal.SIG_BLOCK, []))
            return original_set_wakeup_fd(fd)

        monkeypatch.setattr(signal, "set_wakeup_fd", record_then_arm)
        try:
            with _signal_channel((signal.SIGURG,)):
                pass

            assert blocked_during_setup[0] is True
            assert signal.SIGWINCH in signal.pthread_sigmask(signal.SIG_BLOCK, [])
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

    def test_the_caller_mask_is_restored_when_the_setup_fails(self, monkeypatch):
        """A failed setup must not leave the process with the supervisor's mask."""
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGURG])
        monkeypatch.setattr(os, "pipe", _raise_os_error)
        try:
            with pytest.raises(OSError):
                with _signal_channel((signal.SIGWINCH,)):
                    pass

            assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == {signal.SIGURG} | previous_mask
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

    def test_the_pending_list_is_cleared_by_each_wait(self):
        """A signal is reported once, not repeated on every later wait."""
        with _signal_channel((signal.SIGURG,)) as channel:
            os.kill(os.getpid(), signal.SIGURG)

            assert channel.wait(0.0) == [signal.SIGURG]
            assert channel.wait(0.0) == []

    def test_two_deliveries_of_the_same_signal_are_both_reported(self):
        """Collapsing them would turn a second Ctrl-C into a signal nobody forwards."""
        with _signal_channel((signal.SIGURG,)) as channel:
            channel.note(signal.SIGURG, None)
            channel.note(signal.SIGURG, None)

            assert channel.wait(0.0) == [signal.SIGURG, signal.SIGURG]

    def test_each_wait_returns_its_own_list(self):
        """A batch handed to the caller must not be mutated by the next wait."""
        with _signal_channel((signal.SIGURG,)) as channel:
            channel.note(signal.SIGURG, None)
            first = channel.wait(0.0)
            channel.note(signal.SIGWINCH, None)
            second = channel.wait(0.0)

            assert first == [signal.SIGURG]
            assert second == [signal.SIGWINCH]

    def test_a_signal_the_caller_had_blocked_stays_blocked(self):
        """Setup must restore the mask it replaced instead of unblocking what the caller blocked."""
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGURG])
        try:
            with _signal_channel((signal.SIGURG,)):
                pass

            assert signal.SIGURG in signal.pthread_sigmask(signal.SIG_BLOCK, [])
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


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
        monkeypatch.setattr(probe.supervisor, "_supervise", lambda channel: probe.supervisor._start_shutdown(exit_code=7))

        assert probe.supervisor.run() == 7

    def test_the_sigkill_sweep_runs_after_supervision_not_before(self, monkeypatch):
        """Sweeping before the loop would miss every group the loop itself created."""
        trace: list[str] = []
        supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
        supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: trace.append(f"kill:{signal.Signals(sent_signal).name}"))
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


@pytest.mark.usefixtures("restored_signal_state")
class TestSignalChannelTeardown:
    def test_every_previous_handler_is_reinstalled(self):
        """Restoring only the first handler would leave later signals pointed at a closed channel."""
        watched = (signal.SIGURG, signal.SIGWINCH)
        previous_handlers = {signum: signal.getsignal(signum) for signum in watched}

        with _signal_channel(watched):
            assert all(signal.getsignal(signum) is not previous_handlers[signum] for signum in watched)

        assert {signum: signal.getsignal(signum) for signum in watched} == previous_handlers

    def test_both_ends_of_the_pipe_are_closed_on_the_way_out(self, monkeypatch):
        """Leaking two fds per run would matter for a long-lived supervisor under test."""
        opened_fds: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))

        with _signal_channel((signal.SIGURG,)):
            for fd in opened_fds[0]:
                os.fstat(fd)

        _assert_closed(opened_fds[0])

    def test_the_wakeup_fd_is_released(self):
        """A dangling wakeup fd would make later signals write into a closed pipe."""
        previous_wakeup_fd = _current_wakeup_fd()

        with _signal_channel((signal.SIGURG,)):
            pass

        assert _current_wakeup_fd() == previous_wakeup_fd

    def test_the_pipe_is_closed_even_when_the_body_raises(self, monkeypatch):
        """An exception from the supervised work must not leak either end of the channel's pipe."""
        opened_fds: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))

        with pytest.raises(RuntimeError):
            with _signal_channel((signal.SIGURG,)):
                raise RuntimeError("body failed")

        _assert_closed(opened_fds[0])

    def test_an_outer_channel_keeps_working_after_a_nested_one_is_torn_down(self):
        """Restoring the previous wakeup fd is what keeps an outer channel armed."""
        with _signal_channel((signal.SIGURG,)) as outer:
            with _signal_channel((signal.SIGWINCH,)):
                pass

            os.kill(os.getpid(), signal.SIGURG)

            assert select.select([outer._read_fd], [], [], 0.0)[0] == [outer._read_fd]

    def test_the_wakeup_fd_is_restored_before_the_pipe_is_closed(self, monkeypatch):
        """A signal arriving between the close and the restore would write into a closed fd."""
        teardown_steps: list[str] = []
        monkeypatch.setattr(signal, "set_wakeup_fd", _recording_set_wakeup_fd(teardown_steps))
        monkeypatch.setattr(os, "close", _recording_close(teardown_steps))

        with _signal_channel((signal.SIGURG,)):
            teardown_steps.clear()

        assert teardown_steps == ["set_wakeup_fd", "close", "close"]

    def test_a_previous_wakeup_fd_of_zero_is_still_restored(self, monkeypatch):
        """Treating fd 0 as "no previous fd" would silently disarm the caller's own channel."""
        fake_set_wakeup_fd = _FakeSetWakeupFd(previous_fd=0)
        monkeypatch.setattr(signal, "set_wakeup_fd", fake_set_wakeup_fd)

        with _signal_channel((signal.SIGURG,)):
            pass

        assert fake_set_wakeup_fd.calls[-1] == 0


@pytest.mark.usefixtures("restored_signal_state")
class TestSignalChannelRollback:
    def test_a_failure_while_installing_handlers_rolls_everything_back(self, monkeypatch):
        """A half-installed channel must not leak the pipe or leave the wakeup fd armed."""
        opened_fds: list[tuple[int, int]] = []
        previous_wakeup_fd = _current_wakeup_fd()
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))
        monkeypatch.setattr(signal, "signal", _raise_os_error)

        with pytest.raises(OSError):
            with _signal_channel((signal.SIGURG,)):
                pass

        assert _current_wakeup_fd() == previous_wakeup_fd
        _assert_closed(opened_fds[0])

    def test_a_failure_installing_the_second_handler_restores_the_first(self, monkeypatch):
        """Rollback must undo the handlers already replaced, not only the failed one."""
        previous_handler = signal.getsignal(signal.SIGURG)
        previous_wakeup_fd = _current_wakeup_fd()
        monkeypatch.setattr(signal, "signal", _fail_on_call(2, signal.signal))

        with pytest.raises(OSError):
            with _signal_channel((signal.SIGURG, signal.SIGWINCH)):
                pass

        assert signal.getsignal(signal.SIGURG) is previous_handler
        assert _current_wakeup_fd() == previous_wakeup_fd

    def test_a_failure_arming_the_wakeup_fd_closes_the_pipe(self, monkeypatch):
        """The pipe is created before the wakeup fd is armed, so it must be cleaned up here too."""
        opened_fds: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))
        monkeypatch.setattr(signal, "set_wakeup_fd", _raise_os_error)

        with pytest.raises(OSError):
            with _signal_channel((signal.SIGURG,)):
                pass

        _assert_closed(opened_fds[0])

    @pytest.mark.parametrize("failing_call", [1, 2])
    def test_a_failure_making_either_end_non_blocking_closes_both_ends(self, monkeypatch, failing_call):
        """Whichever end fails, neither may be left open."""
        opened_fds: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))
        monkeypatch.setattr(os, "set_blocking", _fail_on_call(failing_call, os.set_blocking))

        with pytest.raises(OSError):
            with _signal_channel((signal.SIGURG,)):
                pass

        _assert_closed(opened_fds[0])

    def test_a_keyboard_interrupt_during_setup_is_rolled_back_too(self, monkeypatch):
        """Rollback covers BaseException because Ctrl-C during startup is entirely normal."""
        opened_fds: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "pipe", _recording_pipe(opened_fds))
        monkeypatch.setattr(signal, "set_wakeup_fd", _raise_keyboard_interrupt)

        with pytest.raises(KeyboardInterrupt):
            with _signal_channel((signal.SIGURG,)):
                pass

        _assert_closed(opened_fds[0])


@pytest.mark.usefixtures("restored_signal_state")
class TestSignalChannelWait:
    def test_the_wakeup_pipe_is_drained_so_a_later_wait_still_blocks(self):
        """An undrained byte would make every later select return instantly and spin the loop."""
        with _signal_channel((signal.SIGURG,)) as channel:
            os.kill(os.getpid(), signal.SIGURG)

            assert channel.wait(0.0) == [signal.SIGURG]
            assert select.select([channel._read_fd], [], [], 0.0)[0] == []

    def test_an_empty_pipe_does_not_raise(self):
        """Reading a non-blocking pipe with nothing in it must be tolerated, not fatal."""
        with _signal_channel((signal.SIGURG,)) as channel:
            assert channel.wait(0.0) == []

    def test_the_drain_is_large_enough_for_a_realistic_burst(self, monkeypatch):
        """A one-byte read would leave the pipe readable and spin the loop once per queued wakeup."""
        requested_sizes: list[int] = []
        monkeypatch.setattr(os, "read", _recording_read(requested_sizes))

        with _signal_channel((signal.SIGURG,)) as channel:
            channel.wait(0.0)

        assert requested_sizes[0] >= MINIMUM_WAKEUP_DRAIN_SIZE

    def test_the_timeout_is_handed_to_select_unchanged(self, monkeypatch):
        """The loop's computed deadline only works if select actually receives it."""
        recorded: list[tuple[list[int], list[int], list[int], float]] = []
        monkeypatch.setattr(select, "select", _recording_select(recorded))

        with _signal_channel((signal.SIGURG,)) as channel:
            channel.wait(12.5)

            assert recorded == [([channel._read_fd], [], [], 12.5)]

    def test_an_unexpected_read_error_is_not_suppressed(self, monkeypatch):
        """Only a would-block error is expected; anything else hides a real problem."""
        with _signal_channel((signal.SIGURG,)) as channel:
            monkeypatch.setattr(os, "read", _raise_os_error)

            with pytest.raises(OSError):
                channel.wait(0.0)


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


def _supervisor_with_group(monkeypatch) -> _SupervisorProbe:
    supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
    supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
    sent: list[tuple[int, int]] = []

    def killpg(pid: int, sent_signal: int) -> None:
        if sent_signal == 0:
            raise ProcessLookupError()
        sent.append((pid, sent_signal))

    monkeypatch.setattr(os, "killpg", killpg)
    return _SupervisorProbe(supervisor=supervisor, sent=sent)


def _shutting_down_supervisor() -> ProcessSupervisor:
    supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
    supervisor._child_process_group_ids = [PROCESS_GROUP_ID]
    supervisor._shutdown = _Shutdown(exit_code=0, kill_deadline=time.monotonic() + 60.0)
    return supervisor


def _killpg_missing_for(missing_group_ids: set[int]) -> Callable[[int, int], None]:
    def killpg(process_group_id: int, sent_signal: int) -> None:
        if process_group_id in missing_group_ids:
            raise ProcessLookupError()

    return killpg


def _killpg_raising(error: OSError) -> Callable[[int, int], None]:
    def killpg(process_group_id: int, sent_signal: int) -> None:
        raise error

    return killpg


def _record_supervisor(monkeypatch) -> list[dict]:
    created: list[dict] = []

    class _RecordingSupervisor:
        def __init__(self, **kwargs) -> None:
            created.append(kwargs)

        def run(self) -> int:
            return RECORDED_SUPERVISOR_EXIT_CODE

    monkeypatch.setattr(cli_module, "ProcessSupervisor", _RecordingSupervisor)
    return created


def _recording_pipe(opened_fds: list[tuple[int, int]]) -> Callable[[], tuple[int, int]]:
    original_pipe = os.pipe

    def pipe() -> tuple[int, int]:
        fds = original_pipe()
        opened_fds.append(fds)
        return fds

    return pipe


def _recording_select(recorded: list[tuple[list[int], list[int], list[int], float]]) -> Callable[..., tuple]:
    original_select = select.select

    def spy(read_fds, write_fds, error_fds, timeout):
        recorded.append((list(read_fds), list(write_fds), list(error_fds), timeout))
        return original_select(read_fds, write_fds, error_fds, 0.0)

    return spy


def _recording_set_wakeup_fd(steps: list[str]) -> Callable[[int], int]:
    original_set_wakeup_fd = signal.set_wakeup_fd

    def set_wakeup_fd(fd: int) -> int:
        steps.append("set_wakeup_fd")
        return original_set_wakeup_fd(fd)

    return set_wakeup_fd


def _recording_close(steps: list[str]) -> Callable[[int], None]:
    original_close = os.close

    def close(fd: int) -> None:
        steps.append("close")
        original_close(fd)

    return close


def _recording_read(requested_sizes: list[int]) -> Callable[[int, int], bytes]:
    original_read = os.read

    def read(fd: int, size: int) -> bytes:
        requested_sizes.append(size)
        return original_read(fd, size)

    return read


def _fail_on_call(failing_call: int, original: Callable[..., Any]) -> Callable[..., Any]:
    calls = 0

    def wrapper(*args, **kwargs) -> Any:
        nonlocal calls
        calls += 1
        if calls == failing_call:
            raise OSError("call failed")
        return original(*args, **kwargs)

    return wrapper


def _current_wakeup_fd() -> int:
    wakeup_fd = signal.set_wakeup_fd(-1)
    with contextlib.suppress(OSError, ValueError):
        signal.set_wakeup_fd(wakeup_fd)
    return wakeup_fd


def _assert_closed(fds: tuple[int, int]) -> None:
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def _raise_runtime_error(*args, **kwargs) -> None:
    raise RuntimeError("supervision failed")


def _raise_os_error(*args, **kwargs) -> None:
    raise OSError("cannot install the handler")


def _raise_keyboard_interrupt(*args, **kwargs) -> None:
    raise KeyboardInterrupt()


class _FakeSetWakeupFd:
    def __init__(self, *, previous_fd: int) -> None:
        self._previous_fd = previous_fd
        self.calls: list[int] = []

    def __call__(self, fd: int) -> int:
        self.calls.append(fd)
        return self._previous_fd


def _reap_once(pid: int, wait_status: int) -> Callable[[int, int], tuple[int, int]]:
    results = iter([(pid, wait_status)])

    def waitpid(target_pid: int, options: int) -> tuple[int, int]:
        return next(results, (0, 0))

    return waitpid


def _modes(reports: dict[str, dict]) -> dict[str, str]:
    return {index: report["mode"] for index, report in reports.items()}


def _marker_indices(stream: str, marker: str) -> list[str]:
    return [line.removeprefix(marker) for line in stream.splitlines() if line.startswith(marker)]


def _recorded_signals(run: SupervisorRun) -> dict[str, int]:
    expected = len(run.reports())
    wait_until(
        lambda: len(list(run.report_dir.glob("signal-*"))) == expected,
        message="every subprocess to record the signal it received",
    )
    return {path.name.removeprefix("signal-"): int(path.read_text()) for path in run.report_dir.glob("signal-*")}


class _SpawnOnceThenFail:
    def __init__(self, first_result: subprocess.Popen) -> None:
        self._first_result = first_result
        self.calls = 0

    def __call__(self, *args, **kwargs) -> subprocess.Popen:
        self.calls += 1
        if self.calls > 1:
            raise OSError("cannot spawn")
        return self._first_result


def _spawn_once_then_fail() -> _SpawnOnceThenFail:
    return _SpawnOnceThenFail(_FakePopen(pid=PROCESS_GROUP_ID))


def _spawn_distinct_fakes() -> Callable[..., subprocess.Popen]:
    spawned = 0

    def popen(*args, **kwargs) -> subprocess.Popen:
        nonlocal spawned
        spawned += 1
        return _FakePopen(pid=PROCESS_GROUP_ID + spawned)

    return popen


class _WaitpidSpy:
    def __init__(self, results: list[tuple[int, int] | BaseException]) -> None:
        self._results = iter(results)
        self.calls: list[tuple[int, int]] = []

    def __call__(self, pid: int, options: int) -> tuple[int, int]:
        self.calls.append((pid, options))
        result = next(self._results, (0, 0))
        if isinstance(result, BaseException):
            raise result
        return result


@dataclass
class _FakePopen:
    pid: int
    returncode: int | None = None


@dataclass
class _ScriptedChannel:
    wakeups: list[list[int]]
    timeouts: list[float] = field(default_factory=list)

    def wait(self, timeout: float) -> list[int]:
        self.timeouts.append(timeout)
        return self.wakeups.pop(0) if self.wakeups else []


@dataclass
class _OneWakeupChannel:
    first_wakeup: list[int]
    waits: int = 0

    def wait(self, timeout: float) -> list[int]:
        self.waits += 1
        return self.first_wakeup if self.waits == 1 else []


@dataclass
class _SupervisorProbe:
    supervisor: ProcessSupervisor
    sent: list[tuple[int, int]]

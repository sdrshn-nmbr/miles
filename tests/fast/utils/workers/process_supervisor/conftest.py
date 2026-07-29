from __future__ import annotations

import contextlib
import logging
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    CHILD_SCRIPT,
    REPO_ROOT,
    SUPERVISOR_EXIT_TIMEOUT_SECONDS,
    SUPERVISOR_SHUTDOWN_TIMEOUT_SECONDS,
    SupervisorRun,
    _current_wakeup_fd,
    _repo_environment,
    kill_process,
    signal_process_group,
)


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

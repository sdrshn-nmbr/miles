from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import miles.utils.workers.process_supervisor.cli as cli_module
from miles.utils.workers.process_supervisor.child import _Child
from miles.utils.workers.process_supervisor.supervisor import ProcessSupervisor, _Shutdown


REPO_ROOT = Path(__file__).resolve().parents[5]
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


def _fake_child(pid: int, *, index: int = 0) -> _Child:
    return _Child(index=index, process=_FakePopen(pid=pid))


def _supervisor_with_group(monkeypatch) -> _SupervisorProbe:
    supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
    supervisor._children = [_fake_child(PROCESS_GROUP_ID)]
    sent: list[tuple[int, int]] = []

    def killpg(pid: int, sent_signal: int) -> None:
        if sent_signal == 0:
            raise ProcessLookupError()
        sent.append((pid, sent_signal))

    monkeypatch.setattr(os, "killpg", killpg)
    return _SupervisorProbe(supervisor=supervisor, sent=sent)


def _shutting_down_supervisor() -> ProcessSupervisor:
    supervisor = ProcessSupervisor(command=["true"], num_subprocesses=1)
    supervisor._children = [_fake_child(PROCESS_GROUP_ID)]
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

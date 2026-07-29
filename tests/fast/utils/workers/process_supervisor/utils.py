from __future__ import annotations

import ctypes
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from torch.distributed.elastic.multiprocessing.api import SignalException

import miles.utils.workers.process_supervisor.cli as cli_module

REPO_ROOT = Path(__file__).resolve().parents[5]
CHILD_SCRIPT = Path(__file__).resolve().with_name("process_supervisor_child.py")
SUPERVISOR_EXIT_TIMEOUT_SECONDS = 30.0
SUPERVISOR_SHUTDOWN_TIMEOUT_SECONDS = 10.0
GRACE_PERIOD_SECONDS = 0.5
GRACE_PERIOD_UPPER_BOUND_SLACK_SECONDS = 3.0
DOCUMENTED_SUBPROCESS_INDEX_ENV_VAR = "MILES_SUPERVISOR_SUBPROCESS_INDEX"
DOCUMENTED_DEFAULT_GRACE_PERIOD_SECONDS = 30.0
CHILD_PID = 4002
RECORDED_SUPERVISOR_EXIT_CODE = 17


@dataclass
class SupervisorRun:
    process: subprocess.Popen
    report_dir: Path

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


def _fake_context(*, poll_results: dict[int, list[int | None]]) -> _FakeContext:
    handlers = {
        index: _FakeSubprocessHandler(proc=_FakePopen(pid=CHILD_PID + index, poll_results=results))
        for index, results in poll_results.items()
    }
    return _FakeContext(subprocess_handlers=handlers)


def _fake_libc(monkeypatch, *, result: int = 0, errno_value: int = 0) -> _FakeLibc:
    libc = _FakeLibc(result)
    monkeypatch.setattr(ctypes, "CDLL", lambda name, use_errno: libc)
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno_value)
    monkeypatch.setattr(sys, "platform", "linux")
    return libc


def _killpg_spy(monkeypatch, *, missing_group_ids: set[int] | None = None) -> list[tuple[int, int]]:
    sent: list[tuple[int, int]] = []

    def killpg(process_group_id: int, sent_signal: int) -> None:
        if missing_group_ids and process_group_id in missing_group_ids:
            raise ProcessLookupError()
        sent.append((process_group_id, sent_signal))

    monkeypatch.setattr(os, "killpg", killpg)
    return sent


def _advancing_clock(monkeypatch, *, step_seconds: float = 10.0) -> None:
    ticks = itertools.count()
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks) * step_seconds)


def _signal_during_sleep(monkeypatch, received_signal: signal.Signals) -> None:
    slept: list[float] = []

    def sleep(duration: float) -> None:
        slept.append(duration)
        if len(slept) == 1:
            raise SignalException(f"got {received_signal}", sigval=received_signal)

    monkeypatch.setattr(time, "sleep", sleep)


def _sleep_spy(monkeypatch) -> list[float]:
    durations: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda duration: durations.append(duration))
    return durations


def _record_supervisor(monkeypatch) -> list[dict]:
    created: list[dict] = []

    class _RecordingSupervisor:
        def __init__(self, **kwargs) -> None:
            created.append(kwargs)

        def run(self) -> int:
            return RECORDED_SUPERVISOR_EXIT_CODE

    monkeypatch.setattr(cli_module, "ProcessSupervisor", _RecordingSupervisor)
    return created


def _raise_os_error(*args, **kwargs) -> None:
    raise OSError("cannot spawn")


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


class _FakeLibc:
    def __init__(self, result: int) -> None:
        self._result = result
        self.calls: list[tuple[int, ...]] = []

    def prctl(self, *args: int) -> int:
        self.calls.append(args)
        return self._result


@dataclass
class _FakePopen:
    pid: int
    poll_results: list[int | None] = field(default_factory=lambda: [None])

    def poll(self) -> int | None:
        return self.poll_results.pop(0) if len(self.poll_results) > 1 else self.poll_results[0]


@dataclass
class _FakeSubprocessHandler:
    proc: _FakePopen


@dataclass
class _FakeContext:
    subprocess_handlers: dict[int, _FakeSubprocessHandler]

    def pids(self) -> dict[int, int]:
        return {index: handler.proc.pid for index, handler in self.subprocess_handlers.items()}

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    PROCESS_GROUP_ID,
    _fake_libc,
    _fake_process,
    _killpg_raising,
)

import miles.utils.workers.process_supervisor.supervised_process as supervised_process_module
from miles.utils.workers.process_supervisor.supervised_process import (
    SupervisedProcess,
    _process_group_exists,
    die_with_supervisor,
    request_parent_death_signal,
)


class TestSignalGroup:
    def test_the_signal_goes_to_the_process_group_of_the_supervised_process(self, monkeypatch):
        """The process signals its own process group, identified by its own pid."""
        sent: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: sent.append((pid, sent_signal)))
        process = _fake_process(PROCESS_GROUP_ID)

        process.signal_group(signal.SIGTERM)

        assert sent == [(PROCESS_GROUP_ID, signal.SIGTERM)]

    def test_a_group_that_is_already_gone_is_never_signalled_again(self, monkeypatch):
        """Remembering a vanished group is what stops a recycled pgid from being signalled later."""
        process = _fake_process(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(ProcessLookupError()))
        process.signal_group(signal.SIGTERM)

        attempted: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: attempted.append(pid))
        process.signal_group(signal.SIGKILL)

        assert attempted == []

    def test_a_group_we_are_not_allowed_to_signal_is_still_signalled_later(self, monkeypatch):
        """A group that exists but rejects the signal is still alive and stays signallable."""
        process = _fake_process(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(PermissionError()))
        process.signal_group(signal.SIGTERM)

        attempted: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: attempted.append(pid))
        process.signal_group(signal.SIGKILL)

        assert attempted == [PROCESS_GROUP_ID]

    def test_an_unexpected_kill_failure_is_not_swallowed(self, monkeypatch):
        """Only "already gone" and "not allowed" are expected; anything else is a real bug."""
        process = _fake_process(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(OSError("kill failed")))

        with pytest.raises(OSError):
            process.signal_group(signal.SIGTERM)


class TestGroupExists:
    def test_a_live_group_is_reported_alive(self, monkeypatch):
        """A group that accepts the probe signal is alive."""
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: None)
        process = _fake_process(PROCESS_GROUP_ID)

        assert process.group_exists() is True

    def test_a_gone_group_is_remembered_and_never_probed_again(self, monkeypatch):
        """Once the group is observed gone, later calls answer from memory without a probe."""
        process = _fake_process(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(ProcessLookupError()))
        assert process.group_exists() is False

        probed: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append(pid))

        assert process.group_exists() is False
        assert probed == []

    def test_record_exit_marks_the_process_as_not_running(self):
        """A recorded exit flips is_running and stores the code on the process object."""
        process = _fake_process(PROCESS_GROUP_ID)

        process.record_exit(7)

        assert process.is_running is False
        assert process.popen.returncode == 7


class TestParentDeathSignal:
    def test_every_spawned_subprocess_asks_the_kernel_to_kill_it_with_the_supervisor(self, monkeypatch):
        """A SIGKILLed supervisor runs no cleanup, so the ranks must be fate-shared by the kernel."""
        captured: list[dict] = []

        def popen(*args, **kwargs) -> subprocess.Popen:
            captured.append(kwargs)
            return _fake_process(PROCESS_GROUP_ID).popen

        monkeypatch.setattr(subprocess, "Popen", popen)

        SupervisedProcess.spawn(command=["true"], index=0)

        assert captured[0]["preexec_fn"].func is die_with_supervisor
        assert captured[0]["preexec_fn"].keywords == {"supervisor_pid": os.getpid()}

    def test_the_death_signal_asked_for_is_sigkill(self, monkeypatch):
        """SIGTERM could be ignored by the very rank we are trying to get rid of."""
        libc = _fake_libc(monkeypatch)

        request_parent_death_signal()

        assert libc.calls == [(1, signal.SIGKILL, 0, 0, 0)]

    def test_a_platform_without_prctl_is_left_alone(self, monkeypatch):
        """The supervisor still has to run on macOS, where there is no libc.so.6 to load."""
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(ctypes, "CDLL", _raise_on_load)

        request_parent_death_signal()

    def test_a_failing_prctl_is_reported_rather_than_ignored(self, monkeypatch):
        """Silently losing the fate-share would leave ranks holding GPU memory after a crash."""
        _fake_libc(monkeypatch, result=-1, errno_value=22)

        with pytest.raises(OSError) as failure:
            request_parent_death_signal()

        assert failure.value.errno == 22

    def test_a_supervisor_that_died_before_the_exec_takes_the_subprocess_with_it(self, monkeypatch):
        """The death signal is armed too late to fire, so the orphan has to notice and leave."""
        monkeypatch.setattr(supervised_process_module, "request_parent_death_signal", lambda: None)
        monkeypatch.setattr(os, "getppid", lambda: 1)
        exited: list[int] = []
        monkeypatch.setattr(os, "_exit", lambda code: exited.append(code))

        die_with_supervisor(supervisor_pid=os.getpid() + 1)

        assert exited == [1]

    def test_a_subprocess_whose_supervisor_is_still_alive_goes_on_to_exec(self, monkeypatch):
        """The race check must not fire in the normal case, or nothing would ever start."""
        monkeypatch.setattr(supervised_process_module, "request_parent_death_signal", lambda: None)
        exited: list[int] = []
        monkeypatch.setattr(os, "_exit", lambda code: exited.append(code))

        die_with_supervisor(supervisor_pid=os.getppid())

        assert exited == []

    def test_the_death_signal_is_armed_before_the_race_is_checked(self, monkeypatch):
        """Checking first would leave a window where the supervisor dies unnoticed and unarmed."""
        order: list[str] = []
        monkeypatch.setattr(supervised_process_module, "request_parent_death_signal", lambda: order.append("arm"))
        monkeypatch.setattr(os, "getppid", lambda: order.append("check") or 1)
        monkeypatch.setattr(os, "_exit", lambda code: None)

        die_with_supervisor(supervisor_pid=0)

        assert order == ["arm", "check"]


def _raise_on_load(name: str, use_errno: bool) -> None:
    raise OSError(f"{name} cannot be loaded here")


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

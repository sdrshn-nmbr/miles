from __future__ import annotations

import ctypes
import os
import signal
import sys

import pytest
from tests.fast.utils.workers.process_supervisor.utils import _fake_libc

import miles.utils.workers.process_supervisor.parent_death_signal as parent_death_signal_module
from miles.utils.workers.process_supervisor.parent_death_signal import die_with_parent, request_parent_death_signal


class TestRequestParentDeathSignal:
    def test_the_kernel_is_asked_to_kill_this_process_when_its_parent_dies(self, monkeypatch):
        """A supervisor killed by the OOM killer runs no cleanup, so the kernel has to do it."""
        libc = _fake_libc(monkeypatch)

        request_parent_death_signal()

        assert libc.calls == [(1, signal.SIGKILL, 0, 0, 0)]

    def test_the_death_signal_asked_for_is_sigkill(self, monkeypatch):
        """SIGTERM could be ignored by the very subprocess we are trying to get rid of."""
        libc = _fake_libc(monkeypatch)

        request_parent_death_signal()

        assert libc.calls[0][1] == signal.SIGKILL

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


class TestDieWithParent:
    def test_a_parent_that_died_before_the_arming_takes_the_subprocess_with_it(self, monkeypatch):
        """The death signal is armed too late to fire, so the orphan has to notice and leave."""
        _armed_without_a_kernel(monkeypatch)
        monkeypatch.setattr(os, "getppid", lambda: 1)
        exited = _recorded_exit(monkeypatch)

        die_with_parent(parent_pid=os.getpid() + 1)

        assert exited == [1]

    def test_a_subprocess_whose_parent_is_still_alive_carries_on(self, monkeypatch):
        """The race check must not fire in the normal case, or nothing would ever start."""
        _armed_without_a_kernel(monkeypatch)
        exited = _recorded_exit(monkeypatch)

        die_with_parent(parent_pid=os.getppid())

        assert exited == []

    def test_the_death_signal_is_armed_before_the_race_is_checked(self, monkeypatch):
        """Checking first would leave a window where the parent dies unnoticed and unarmed."""
        order: list[str] = []
        monkeypatch.setattr(parent_death_signal_module, "request_parent_death_signal", lambda: order.append("arm"))
        monkeypatch.setattr(os, "getppid", lambda: order.append("check") or 1)
        _recorded_exit(monkeypatch)

        die_with_parent(parent_pid=0)

        assert order == ["arm", "check"]


def _raise_on_load(name: str, use_errno: bool) -> None:
    raise OSError(f"{name} cannot be loaded here")


def _armed_without_a_kernel(monkeypatch) -> None:
    monkeypatch.setattr(parent_death_signal_module, "request_parent_death_signal", lambda: None)


def _recorded_exit(monkeypatch) -> list[int]:
    exited: list[int] = []
    monkeypatch.setattr(os, "_exit", lambda code: exited.append(code))
    return exited

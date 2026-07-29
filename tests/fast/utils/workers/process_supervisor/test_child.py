from __future__ import annotations

import os
import signal

import pytest

from miles.utils.workers.process_supervisor.child import _process_group_exists
from tests.fast.utils.workers.process_supervisor.utils import (
    PROCESS_GROUP_ID,
    _fake_child,
    _killpg_raising,
)


class TestSignalGroup:
    def test_the_signal_goes_to_the_process_group_of_the_child(self, monkeypatch):
        """The child signals its own process group, identified by its own pid."""
        sent: list[tuple[int, int]] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: sent.append((pid, sent_signal)))
        child = _fake_child(PROCESS_GROUP_ID)

        child.signal_group(signal.SIGTERM)

        assert sent == [(PROCESS_GROUP_ID, signal.SIGTERM)]

    def test_a_group_that_is_already_gone_is_never_signalled_again(self, monkeypatch):
        """Remembering a vanished group is what stops a recycled pgid from being signalled later."""
        child = _fake_child(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(ProcessLookupError()))
        child.signal_group(signal.SIGTERM)

        attempted: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: attempted.append(pid))
        child.signal_group(signal.SIGKILL)

        assert attempted == []

    def test_a_group_we_are_not_allowed_to_signal_is_still_signalled_later(self, monkeypatch):
        """A group that exists but rejects the signal is still alive and stays signallable."""
        child = _fake_child(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(PermissionError()))
        child.signal_group(signal.SIGTERM)

        attempted: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: attempted.append(pid))
        child.signal_group(signal.SIGKILL)

        assert attempted == [PROCESS_GROUP_ID]

    def test_an_unexpected_kill_failure_is_not_swallowed(self, monkeypatch):
        """Only "already gone" and "not allowed" are expected; anything else is a real bug."""
        child = _fake_child(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(OSError("kill failed")))

        with pytest.raises(OSError):
            child.signal_group(signal.SIGTERM)


class TestGroupExists:
    def test_a_live_group_is_reported_alive(self, monkeypatch):
        """A group that accepts the probe signal is alive."""
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: None)
        child = _fake_child(PROCESS_GROUP_ID)

        assert child.group_exists() is True

    def test_a_gone_group_is_remembered_and_never_probed_again(self, monkeypatch):
        """Once the group is observed gone, later calls answer from memory without a probe."""
        child = _fake_child(PROCESS_GROUP_ID)
        monkeypatch.setattr(os, "killpg", _killpg_raising(ProcessLookupError()))
        assert child.group_exists() is False

        probed: list[int] = []
        monkeypatch.setattr(os, "killpg", lambda pid, sent_signal: probed.append(pid))

        assert child.group_exists() is False
        assert probed == []

    def test_record_exit_marks_the_child_as_not_running(self):
        """A recorded exit flips is_running and stores the code on the process object."""
        child = _fake_child(PROCESS_GROUP_ID)

        child.record_exit(7)

        assert child.is_running is False
        assert child.process.returncode == 7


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

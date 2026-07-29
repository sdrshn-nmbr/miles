from __future__ import annotations

import os

import pytest

import miles.utils.workers.process_supervisor.subprocess_entrypoint as subprocess_entrypoint_module
from miles.utils.workers.process_supervisor.subprocess_entrypoint import main

SUPERVISOR_PID = 4242


class TestSubprocessEntrypoint:
    def test_the_supervised_command_replaces_the_shim(self, monkeypatch):
        """Exec keeps the pid the supervisor already knows and leaves no extra process behind."""
        _armed_without_a_kernel(monkeypatch)
        execed = _recorded_exec(monkeypatch)

        main([str(SUPERVISOR_PID), "sleep", "1"])

        assert execed == [("sleep", ["sleep", "1"])]

    def test_the_death_signal_is_armed_before_the_command_starts(self, monkeypatch):
        """Arming after the exec is impossible, so the shim exists purely to do it first."""
        order: list[str] = []
        monkeypatch.setattr(subprocess_entrypoint_module, "die_with_parent", lambda **kwargs: order.append("arm"))
        monkeypatch.setattr(os, "execvp", lambda file, args: order.append("exec"))

        main([str(SUPERVISOR_PID), "sleep", "1"])

        assert order == ["arm", "exec"]

    def test_the_supervisor_pid_is_taken_from_the_first_argument(self, monkeypatch):
        """The shim cannot read the supervisor pid itself once it has been reparented."""
        armed: list[int] = []
        monkeypatch.setattr(
            subprocess_entrypoint_module, "die_with_parent", lambda *, parent_pid: armed.append(parent_pid)
        )
        _recorded_exec(monkeypatch)

        main([str(SUPERVISOR_PID), "sleep", "1"])

        assert armed == [SUPERVISOR_PID]

    def test_a_command_that_cannot_be_executed_exits_nonzero_with_a_readable_message(self, monkeypatch):
        """A typo in the entrypoint must fail the rank rather than raise an opaque traceback."""
        _armed_without_a_kernel(monkeypatch)
        monkeypatch.setattr(os, "execvp", _raise_file_not_found)

        with pytest.raises(SystemExit) as failure:
            main([str(SUPERVISOR_PID), "definitely-not-an-executable"])

        assert "definitely-not-an-executable" in str(failure.value.code)

    def test_the_process_arguments_are_used_when_no_argv_is_given(self, monkeypatch):
        """The shim is started by torchelastic as a module, so it reads its own argv."""
        _armed_without_a_kernel(monkeypatch)
        execed = _recorded_exec(monkeypatch)
        monkeypatch.setattr("sys.argv", ["subprocess_entrypoint", str(SUPERVISOR_PID), "sleep", "1"])

        main()

        assert execed == [("sleep", ["sleep", "1"])]


def _armed_without_a_kernel(monkeypatch) -> None:
    monkeypatch.setattr(subprocess_entrypoint_module, "die_with_parent", lambda **kwargs: None)


def _recorded_exec(monkeypatch) -> list[tuple[str, list[str]]]:
    execed: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(os, "execvp", lambda file, args: execed.append((file, args)))
    return execed


def _raise_file_not_found(file: str, args: list[str]) -> None:
    raise FileNotFoundError(2, "No such file or directory")

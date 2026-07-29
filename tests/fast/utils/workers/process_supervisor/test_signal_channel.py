from __future__ import annotations

import os
import select
import signal

import pytest
from tests.fast.utils.workers.process_supervisor.utils import (
    MINIMUM_WAKEUP_DRAIN_SIZE,
    _assert_closed,
    _current_wakeup_fd,
    _fail_on_call,
    _FakeSetWakeupFd,
    _raise_keyboard_interrupt,
    _raise_os_error,
    _recording_close,
    _recording_pipe,
    _recording_read,
    _recording_select,
    _recording_set_wakeup_fd,
)

from miles.utils.workers.process_supervisor.signal_channel import _signal_channel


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

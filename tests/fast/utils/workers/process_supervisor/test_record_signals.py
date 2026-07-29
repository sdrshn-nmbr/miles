from __future__ import annotations

import os
import signal

import pytest

from miles.utils.workers.process_supervisor.supervisor import _record_signals


@pytest.mark.usefixtures("restored_signal_state")
class TestRecordSignals:
    def test_a_real_signal_is_recorded_in_arrival_order(self):
        """The handlers are actually installed, and two signals keep the order they arrived in."""
        with _record_signals((signal.SIGURG, signal.SIGWINCH)) as received:
            os.kill(os.getpid(), signal.SIGWINCH)
            os.kill(os.getpid(), signal.SIGURG)

        assert received == [signal.SIGWINCH, signal.SIGURG]

    def test_two_deliveries_of_the_same_signal_are_both_recorded(self):
        """Collapsing them would turn a second Ctrl-C into a signal nobody forwards."""
        with _record_signals((signal.SIGURG,)) as received:
            os.kill(os.getpid(), signal.SIGURG)
            os.kill(os.getpid(), signal.SIGURG)

        assert received == [signal.SIGURG, signal.SIGURG]

    def test_a_signal_that_was_not_asked_for_is_not_recorded(self):
        """Only the signals the supervisor forwards get a handler."""
        with _record_signals((signal.SIGURG,)) as received:
            os.kill(os.getpid(), signal.SIGWINCH)

        assert received == []

    def test_every_previous_handler_is_reinstalled(self):
        """Leaving a handler behind would let a later signal append to a list nobody reads."""
        watched = (signal.SIGURG, signal.SIGWINCH)
        previous_handlers = {signum: signal.getsignal(signum) for signum in watched}

        with _record_signals(watched):
            assert all(signal.getsignal(signum) is not previous_handlers[signum] for signum in watched)

        assert {signum: signal.getsignal(signum) for signum in watched} == previous_handlers

    def test_the_handlers_are_restored_even_when_the_body_raises(self):
        """An exception from the supervised work must not leave the handlers installed."""
        previous_handler = signal.getsignal(signal.SIGURG)

        with pytest.raises(RuntimeError):
            with _record_signals((signal.SIGURG,)):
                raise RuntimeError("body failed")

        assert signal.getsignal(signal.SIGURG) is previous_handler

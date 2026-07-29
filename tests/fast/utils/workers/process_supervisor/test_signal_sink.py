from __future__ import annotations

import os
import signal

import pytest
from tests.fast.utils.workers.process_supervisor.utils import _drain, _signal_sink

from miles.utils.workers.process_supervisor.supervisor import _SignalSink


@pytest.mark.usefixtures("restored_signal_state")
class TestSignalSink:
    def test_a_real_signal_is_recorded_in_arrival_order(self):
        """The handlers are actually installed, and two signals keep the order they arrived in."""
        sink = _SignalSink.create((signal.SIGURG, signal.SIGWINCH))

        os.kill(os.getpid(), signal.SIGWINCH)
        os.kill(os.getpid(), signal.SIGURG)

        assert _drain(sink) == [signal.SIGWINCH, signal.SIGURG]

    def test_two_deliveries_of_the_same_signal_are_both_recorded(self):
        """Collapsing them would turn a second Ctrl-C into a signal nobody forwards."""
        sink = _SignalSink.create((signal.SIGURG,))

        os.kill(os.getpid(), signal.SIGURG)
        os.kill(os.getpid(), signal.SIGURG)

        assert _drain(sink) == [signal.SIGURG, signal.SIGURG]

    def test_a_signal_that_was_not_asked_for_is_not_recorded(self):
        """Only the signals the supervisor forwards get a handler."""
        sink = _SignalSink.create((signal.SIGURG,))

        os.kill(os.getpid(), signal.SIGWINCH)

        assert _drain(sink) == []

    def test_a_handler_is_installed_for_every_signal_that_was_asked_for(self):
        """A signal left on its default handler would kill the supervisor instead of being forwarded."""
        watched = (signal.SIGURG, signal.SIGWINCH)
        previous_handlers = {signum: signal.getsignal(signum) for signum in watched}

        _SignalSink.create(watched)

        assert all(signal.getsignal(signum) is not previous_handlers[signum] for signum in watched)

    def test_an_empty_sink_pops_nothing(self):
        """The supervise loop reads the sink on every poll, so an empty one must not raise."""
        assert _signal_sink().pop() is None

    def test_the_signals_are_popped_one_at_a_time_in_arrival_order(self):
        """Every pop hands back a single signal so the caller forwards each delivery separately."""
        sink = _signal_sink(signal.SIGTERM, signal.SIGINT)

        assert [sink.pop(), sink.pop(), sink.pop()] == [signal.SIGTERM, signal.SIGINT, None]

from __future__ import annotations

import time


class Shutdown:
    def __init__(self, *, exit_code: int, grace_period_seconds: float) -> None:
        self.exit_code = exit_code
        self.kill_deadline = time.monotonic() + grace_period_seconds
        self.sigkill_sent = False

    def escalation_due(self) -> bool:
        return not self.sigkill_sent and self.kill_deadline <= time.monotonic()

    def still_waits_for_descendants(self) -> bool:
        return not self.sigkill_sent

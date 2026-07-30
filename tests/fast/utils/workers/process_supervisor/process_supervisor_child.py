from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType

from miles.utils.workers.process_supervisor.supervisor import SUBPROCESS_INDEX_ENV_VAR

ENV_MARKER_VAR = "MILES_TEST_ENV_MARKER"
STDOUT_MARKER = "child-stdout-"
STDERR_MARKER = "child-stderr-"

MODE_SLEEP = "sleep"
MODE_EXIT = "exit"
MODE_SUICIDE = "suicide"
MODE_IGNORE_SIGTERM = "ignore-sigterm"
MODE_RECORD_SIGNAL = "record-signal"

REPORT_WAIT_TIMEOUT_SECONDS = 30.0
_STUBBORN_GRANDCHILD = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "open(sys.argv[1], 'w').close()\n"
    "while True: time.sleep(3600)"
)
_PLAIN_GRANDCHILD = "import sys, time\nopen(sys.argv[1], 'w').close()\nwhile True: time.sleep(3600)"


def main() -> int:
    args = _build_parser().parse_args()
    report_dir = Path(args.report_dir)
    index = os.environ.get(SUBPROCESS_INDEX_ENV_VAR, "missing")
    selected = args.only_index is None or args.only_index == index
    mode = args.mode if selected else MODE_SLEEP

    report: dict[str, object] = {
        "index": index,
        "pid": os.getpid(),
        "process_group_id": os.getpgrp(),
        "session_id": os.getsid(0),
        "mode": mode,
        "env_marker": os.environ.get(ENV_MARKER_VAR),
    }

    if args.emit_stream_markers:
        print(f"{STDOUT_MARKER}{index}", flush=True)
        print(f"{STDERR_MARKER}{index}", file=sys.stderr, flush=True)

    if mode == MODE_IGNORE_SIGTERM:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if mode == MODE_RECORD_SIGNAL or args.record_signal:
        recorder = _make_signal_recorder(report_dir=report_dir, index=index)
        signal.signal(signal.SIGTERM, recorder)
        signal.signal(signal.SIGINT, recorder)
    if args.spawn_grandchild and selected:
        report["grandchild_pid"] = _spawn_grandchild(
            report_dir=report_dir, index=index, stubborn=args.stubborn_grandchild
        )

    _write_report(report_dir=report_dir, index=index, report=report)
    if selected and args.wait_for_reports is not None:
        _wait_for_reports(report_dir=report_dir, count=args.wait_for_reports)

    if mode == MODE_EXIT:
        _publish_atomically(path=report_dir / f"exited-at-{index}", content=repr(time.monotonic()))
        return args.exit_code
    if mode == MODE_SUICIDE:
        os.kill(os.getpid(), signal.SIGKILL)

    _sleep_forever()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=[MODE_SLEEP, MODE_EXIT, MODE_SUICIDE, MODE_IGNORE_SIGTERM, MODE_RECORD_SIGNAL],
    )
    parser.add_argument("--only-index", default=None)
    parser.add_argument("--record-signal", action="store_true")
    parser.add_argument("--spawn-grandchild", action="store_true")
    parser.add_argument("--stubborn-grandchild", action="store_true")
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--wait-for-reports", type=int, default=None)
    parser.add_argument("--emit-stream-markers", action="store_true")
    return parser


def _wait_for_reports(*, report_dir: Path, count: int) -> None:
    _wait_until(
        lambda: len(list(report_dir.glob("child-*.json"))) >= count,
        message=f"{count} sibling reports",
    )


def _spawn_grandchild(*, report_dir: Path, index: str, stubborn: bool) -> int:
    ready_path = report_dir / f"grandchild-ready-{index}"
    source = _STUBBORN_GRANDCHILD if stubborn else _PLAIN_GRANDCHILD
    grandchild = subprocess.Popen([sys.executable, "-c", source, str(ready_path)])
    _wait_until(ready_path.exists, message="the grandchild to install its signal handler")
    return grandchild.pid


def _wait_until(predicate: Callable[[], bool], *, message: str) -> None:
    deadline = time.monotonic() + REPORT_WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)

    raise TimeoutError(f"Timed out waiting for {message}")


def _make_signal_recorder(*, report_dir: Path, index: str) -> Callable[[int, FrameType | None], None]:
    def handler(signum: int, frame: FrameType | None) -> None:
        _publish_atomically(path=report_dir / f"signal-{index}", content=str(signum))
        sys.exit(0)

    return handler


def _write_report(*, report_dir: Path, index: str, report: dict[str, object]) -> None:
    _publish_atomically(path=report_dir / f"child-{index}.json", content=json.dumps(report))


def _publish_atomically(*, path: Path, content: str) -> None:
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_text(content)
    os.replace(temp_path, path)


def _sleep_forever() -> None:
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    sys.exit(main())

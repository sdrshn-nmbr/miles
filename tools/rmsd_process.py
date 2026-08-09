from collections.abc import Iterator
from contextlib import contextmanager
import os
import subprocess
import sys
import tempfile


def stop_process(process: subprocess.Popen, *, timeout: float = 10) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        process.kill()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"Process {process.pid} did not exit after SIGKILL.", file=sys.stderr)


@contextmanager
def tailscale_proxy(auth_key: str, hostname: str) -> Iterator[str]:
    environment = os.environ.copy()
    for variable in ("RMSD_JUDGE_TOKEN", "TAILSCALE_AUTHKEY"):
        environment.pop(variable, None)
    process = subprocess.Popen(
        [
            "tailscaled",
            "--tun=userspace-networking",
            "--outbound-http-proxy-listen=127.0.0.1:1080",
        ],
        env=environment,
    )
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as auth_key_file:
            auth_key_file.write(auth_key)
            auth_key_file.flush()
            subprocess.run(
                [
                    "tailscale",
                    "up",
                    f"--auth-key=file:{auth_key_file.name}",
                    f"--hostname={hostname}",
                    "--timeout=30s",
                ],
                check=True,
                env=environment,
            )
        yield "http://127.0.0.1:1080"
    finally:
        stop_process(process)

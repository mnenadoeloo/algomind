"""Run untrusted Python code on one input: separate process, time and memory limits, no network.

Isolation here is for the homework environment (rlimits, empty cwd, `unshare`). The pilot must
run the same interface inside a container (no network, read-only filesystem, seccomp).
"""

import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MEMORY = 256 * 1024 * 1024
OUTPUT_LIMIT = 1_000_000


def _network_isolation():
    """No network and own PID space (cannot signal the server), if `unshare` works here."""
    if not shutil.which("unshare"):
        return []
    command = ["unshare", "-rnpf", "--kill-child"]
    try:
        probe = subprocess.run([*command, "true"], capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return command if probe.returncode == 0 else []


_NO_NET = _network_isolation()
NETWORK_ISOLATED = bool(_NO_NET)


def _limits(seconds):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
        resource.setrlimit(resource.RLIMIT_CPU, (int(seconds) + 1, int(seconds) + 1))
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))

    return apply


def run(code, stdin, seconds=2.0):
    """Return (status, stdout, elapsed): status is ok, runtime_error or time_limit."""
    with tempfile.TemporaryDirectory() as cwd:
        path = Path(cwd) / "main.py"
        path.write_text(code)
        start = time.monotonic()
        with tempfile.TemporaryFile("w+", errors="replace") as out:
            try:
                done = subprocess.run(
                    [*_NO_NET, sys.executable, "-I", str(path)],
                    input=stdin,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    cwd=cwd,
                    timeout=seconds,
                    preexec_fn=_limits(seconds),
                    env={},
                )
            except subprocess.TimeoutExpired:
                return "time_limit", "", time.monotonic() - start
            status = "ok" if done.returncode == 0 else "runtime_error"
            elapsed = time.monotonic() - start
            out.seek(0)
            return status, out.read(), elapsed

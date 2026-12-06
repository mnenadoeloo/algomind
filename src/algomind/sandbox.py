"""Run untrusted Python code on one input: separate process, time and memory limits, no network.

Isolation here is for the homework environment (rlimits, empty cwd, `unshare -n`). The pilot must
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
_NO_NET = ["unshare", "-rn"] if shutil.which("unshare") else []


def _limits(seconds):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
        resource.setrlimit(resource.RLIMIT_CPU, (int(seconds) + 1, int(seconds) + 1))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))

    return apply


def run(code, stdin, seconds=2.0):
    """Return (status, stdout, elapsed): status is ok, runtime_error or time_limit."""
    with tempfile.TemporaryDirectory() as cwd:
        path = Path(cwd) / "main.py"
        path.write_text(code)
        start = time.monotonic()
        try:
            done = subprocess.run(
                [*_NO_NET, sys.executable, "-I", str(path)],
                input=stdin,
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=seconds,
                preexec_fn=_limits(seconds),
                env={},
            )
        except subprocess.TimeoutExpired:
            return "time_limit", "", time.monotonic() - start
        status = "ok" if done.returncode == 0 else "runtime_error"
        return status, done.stdout[:OUTPUT_LIMIT], time.monotonic() - start

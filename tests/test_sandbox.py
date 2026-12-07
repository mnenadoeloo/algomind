import pytest

from algomind import sandbox


def test_runs_code_and_returns_output():
    status, out, _ = sandbox.run("print(int(input()) * 2)", "21\n")
    assert (status, out.strip()) == ("ok", "42")


def test_infinite_loop_hits_time_limit():
    assert sandbox.run("while True: pass", "", seconds=0.5)[0] == "time_limit"


def test_crash_is_runtime_error():
    assert sandbox.run("1 / 0", "")[0] == "runtime_error"


@pytest.mark.skipif(not sandbox.NETWORK_ISOLATED, reason="unshare -rn not permitted here")
def test_no_network():
    code = "import socket\ns = socket.socket()\ns.settimeout(1)\ns.connect(('1.1.1.1', 80))"
    assert sandbox.run(code, "")[0] == "runtime_error"


def test_memory_limit():
    assert sandbox.run("x = bytearray(10**9)", "")[0] == "runtime_error"


def test_endless_output_is_cut_off():
    status, out, _ = sandbox.run("while True: print('x' * 10000)", "")
    assert status != "ok" and len(out) <= sandbox.OUTPUT_LIMIT


def test_code_cannot_see_server_processes():
    if sandbox.NETWORK_ISOLATED:
        assert sandbox.run("import os; print(os.getpid())", "")[1].strip() == "1"


def test_code_cannot_replace_its_output():
    code = (
        "import os\n"
        "if os.path.exists('stdout'): os.remove('stdout')\n"
        "os.mkfifo('stdout')\n"
        "print(1)"
    )
    assert sandbox.run(code, "")[:2] == ("ok", "1\n")

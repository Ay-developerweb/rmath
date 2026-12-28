import subprocess
import sys

import pytest

SCRIPT = """
import os, signal, threading, warnings
from rmath.array import Array
from rmath.vector import Vector

warnings.simplefilter("ignore", DeprecationWarning)
N = 100_000

def work():
    a = Array([[1.0] * 400 for _ in range(400)])
    assert Vector([1.0] * N).sum() == N
    assert (a @ a).sum() == 400.0 ** 3

def fork(body):
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)  # a hang kills the child instead of the test run
        code = 1
        try:
            body()
            code = 0
        finally:
            os._exit(code)
    assert os.waitpid(pid, 0)[1] == 0

def in_threads():
    failed = []
    def run():
        try:
            work()
        except BaseException as e:
            failed.append(e)
    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failed

def child():
    work()
    in_threads()
    fork(work)

work()  # start the parent's pools
fork(child)
work()
print("ok")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no fork on Windows")
def test_forked_child_can_run_parallel_operations():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr

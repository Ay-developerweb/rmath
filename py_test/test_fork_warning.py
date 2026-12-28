import subprocess
import sys

import pytest

SCRIPT = """
import os, warnings
from rmath.vector import Vector

Vector([1.0] * 100_000).sum()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pid = os.fork()
    if pid == 0:
        os._exit(0)
os.waitpid(pid, 0)
print(any("rmath" in str(w.message) for w in caught))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="fork warning is Linux only")
def test_fork_after_parallel_work_warns():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "True", out.stderr

"""Time and memory report shared by the examples (standard library only).

Memory is the whole process, so it includes the Python interpreter and the Rust side
(Rust allocations are invisible to tracemalloc, which is why it is not used here).
"""
import os
import sys
import time
from contextlib import contextmanager


def _rss_bytes():
    """(current, peak) resident memory of this process in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return (c.WorkingSetSize, c.PeakWorkingSetSize) if ok else (0, 0)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak if sys.platform == "darwin" else peak * 1024
    try:
        with open("/proc/self/statm") as f:
            cur = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        cur = peak
    return cur, peak


@contextmanager
def measure(name, steps=None, unit="epoch"):
    """Print wall time, CPU time and memory for the block. `steps` adds a per-step rate."""
    cur0, _ = _rss_bytes()
    w0, c0 = time.perf_counter(), time.process_time()
    result = {}
    yield result
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    cur1, peak = _rss_bytes()
    mb = 1024 * 1024
    line = (f"[{name}] time {wall:.3f}s  cpu {cpu:.3f}s  "
            f"memory {cur1 / mb:.1f} MB (+{max(cur1 - cur0, 0) / mb:.1f} MB)  peak {peak / mb:.1f} MB")
    if steps:
        line += f"  {steps / wall:,.0f} {unit}s/s"
    print(line)
    result.update(name=name, wall_s=wall, cpu_s=cpu, rss_mb=cur1 / mb, peak_mb=peak / mb)

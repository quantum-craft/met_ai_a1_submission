"""Shared helpers for the benchmark scripts: timing, machine description, result files."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
RESULTS = Path(__file__).resolve().parent / "results"

import fabclash as fc  # noqa: E402

STATUS = fc.STATUS_NAMES


def machine():
    """What the numbers were measured on (no host or user names)."""
    cpu = platform.processor()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        cpu = out or cpu
    except Exception:
        pass
    gpu = None
    if fc.has_cuda:
        try:
            gpu = fc.Gpu().device
        except RuntimeError:
            gpu = None
    return dict(cpu=cpu, hardware_threads=fc.hardware_threads(), gpu=gpu, os=f"{platform.system()} {platform.release()}",
                python=platform.python_version(), date=time.strftime("%Y-%m-%d"))


def _working_set():
    """(current, peak) working set of this process in bytes (Windows); None elsewhere."""
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return None
    return pmc.WorkingSetSize, pmc.PeakWorkingSetSize


def rss_mb():
    """Working set of this process in MB (Windows); None elsewhere."""
    m = _working_set()
    return None if m is None else m[0] / 1e6


def peak_rss_mb():
    """The largest working set this process has had so far, in MB (Windows); None elsewhere."""
    m = _working_set()
    return None if m is None else m[1] / 1e6


def repeat(fn, reps):
    """Run fn() reps times; return (best, median, the best run's result) by result['t_total']."""
    runs = sorted((fn() for _ in range(reps)), key=lambda r: r["t_total"])
    return runs[0]["t_total"], runs[len(runs) // 2]["t_total"], runs[0]


def gpu_state():
    """Clock and performance state of the (first) GPU as its driver reports them; None without nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.graphics,clocks.max.graphics,pstate", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        cur, top, pstate = (x.strip() for x in out.split(","))
        return dict(clock_mhz=float(cur), max_clock_mhz=float(top), pstate=pstate)
    except Exception:
        return None


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"[bench] wrote {path.relative_to(ROOT)}")
    return path


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def clash_counts(scene):
    from collections import Counter

    c = Counter(STATUS[int(x)] for x in scene.clashes()["status"])
    return dict(c)


def clash_key(scene):
    c = scene.clashes()
    return sorted(zip(c["a"].tolist(), c["b"].tolist(), c["status"].tolist()))

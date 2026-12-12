"""Cross-platform process CPU and RAM telemetry for Windows and macOS."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
import sys
import time


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


@dataclass(frozen=True, slots=True)
class ProcessStats:
    cpu_percent: float
    ram_mb: float


def _ft_to_seconds(ft: _FileTime) -> float:
    raw = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
    return raw / 10_000_000.0


class ProcessMonitor:
    """Samples current process CPU utilization (%) and RAM working set / RSS (MB)."""

    def __init__(self) -> None:
        self._cpu_count = max(1, os.cpu_count() or 1)
        self._last_wall = time.perf_counter()
        self._last_proc_cpu = self._read_proc_cpu_seconds()

    def _read_proc_cpu_seconds(self) -> float:
        if os.name != "nt":
            return time.process_time()
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        c_t, e_t, k_t, u_t = _FileTime(), _FileTime(), _FileTime(), _FileTime()
        if kernel32.GetProcessTimes(
            handle, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)
        ):
            return _ft_to_seconds(k_t) + _ft_to_seconds(u_t)
        return time.process_time()

    def _read_ram_mb(self) -> float:
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(pmc)
            if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
            return 0.0

        try:
            import resource

            maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            # macOS reports ru_maxrss in bytes; Linux reports kilobytes
            if sys.platform == "darwin":
                return maxrss / (1024.0 * 1024.0)
            return maxrss / 1024.0
        except Exception:
            return 0.0

    def sample(self) -> ProcessStats:
        now = time.perf_counter()
        proc_cpu = self._read_proc_cpu_seconds()
        dt_wall = max(1e-4, now - self._last_wall)
        dt_cpu = max(0.0, proc_cpu - self._last_proc_cpu)
        self._last_wall = now
        self._last_proc_cpu = proc_cpu
        cpu_pct = min(100.0, (dt_cpu / (dt_wall * self._cpu_count)) * 100.0)
        return ProcessStats(cpu_percent=cpu_pct, ram_mb=self._read_ram_mb())

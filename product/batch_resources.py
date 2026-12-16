"""Host load and Windows job limits for the offline FBX workers."""
from contextlib import contextmanager
import ctypes as ct
import os
import time
from uuid import uuid4

MIB = 1024**2

if os.name == "nt":
    from ctypes import wintypes as win

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = win.HANDLE
    kernel.OpenJobObjectW.restype = win.HANDLE
    kernel.GetCurrentProcess.restype = win.HANDLE

    class MemoryStatus(ct.Structure):
        _fields_ = [("length",win.DWORD),("load",win.DWORD),("total",ct.c_uint64),
                    ("available",ct.c_uint64),("remaining",ct.c_uint64*5)]

    class BasicLimits(ct.Structure):
        _fields_ = [("times",ct.c_int64*2),("flags",win.DWORD),("working_sets",ct.c_size_t*2),
                    ("processes",win.DWORD),("affinity",ct.c_size_t),("priority",win.DWORD),
                    ("scheduling",win.DWORD)]

    class ExtendedLimits(ct.Structure):
        _fields_ = [("basic",BasicLimits),("io",ct.c_uint64*6),("process_limit",ct.c_size_t),
                    ("job_limit",ct.c_size_t),("peak_process",ct.c_size_t),("peak_job",ct.c_size_t)]

    def checked(value):
        if not value:
            raise ct.WinError(ct.get_last_error())
        return value


class HostLoad:
    def __init__(self):
        self.cpus = os.cpu_count() or 1
        if os.name == "nt":
            self.previous = self._times()
        else:
            import psutil
            self.psutil = psutil
            psutil.cpu_percent()

    @staticmethod
    def _times():
        idle,system,user = ct.c_uint64(),ct.c_uint64(),ct.c_uint64()
        checked(kernel.GetSystemTimes(ct.byref(idle),ct.byref(system),ct.byref(user)))
        return idle.value,system.value+user.value

    def sample(self):
        if os.name != "nt":
            mem = self.psutil.virtual_memory()
            return self.psutil.cpu_percent(),mem.total,mem.available
        idle,total = self._times()
        last_idle,last_total = self.previous
        self.previous = idle,total
        cpu = 100*(1-(idle-last_idle)/max(1,total-last_total))
        memory = MemoryStatus()
        memory.length = ct.sizeof(memory)
        checked(kernel.GlobalMemoryStatusEx(ct.byref(memory)))
        return round(max(0.,min(100.,cpu)),1),memory.total,memory.available


def capacity(cpus,cpu,ram,available,options,running=0):
    """Bound new admissions, accounting for the system load including running workers."""
    cpu_cap = max(1,int(cpus*options.cpu_percent/100))
    free_cpu = max(0,int((options.cpu_percent-cpu)*cpus/100))
    if cpu < options.cpu_percent:
        free_cpu = max(1,free_cpu)
    memory_cap = int(ram*options.memory_percent/100)
    free_memory = max(0,memory_cap-(ram-available))
    reserve = options.worker_memory_mb*MIB
    maximum = min(options.workers,cpu_cap,memory_cap//reserve)
    # Allow for memory spikes during SDK import and export, even for already active jobs.
    additional = min(maximum-running, free_cpu, free_memory//reserve-running)
    return maximum,max(0,additional)


def worker_stats():
    """Windows lifetime resource counters for the per-file worker log."""
    if os.name != "nt":
        return ""
    process = win.HANDLE(kernel.GetCurrentProcess())
    # PROCESS_MEMORY_COUNTERS contains two DWORDs followed by eight SIZE_Ts.
    class MemoryCounters(ct.Structure):
        _fields_ = [("size",win.DWORD),("faults",win.DWORD),("peak_rss",ct.c_size_t),
                    ("other",ct.c_size_t*7)]
    usage = MemoryCounters()
    usage.size = ct.sizeof(usage)
    if kernel.K32GetProcessMemoryInfo(process,ct.byref(usage),usage.size):
        return f"worker CPU={time.process_time():.3f}s peak_rss={usage.peak_rss/MIB:.1f}MiB"
    return ""


@contextmanager
def worker_job(cpu_percent,memory_bytes):
    """A single job bounds all workers together. Closing the supervisor kills orphan workers."""
    if os.name != "nt":
        yield None
        return
    name = "Local\\MotionBridge-"+uuid4().hex
    handle = win.HANDLE(checked(kernel.CreateJobObjectW(None,name)))
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000 | 0x200  # KILL_ON_JOB_CLOSE | JOB_MEMORY
        limits.job_limit = memory_bytes
        checked(kernel.SetInformationJobObject(handle,9,ct.byref(limits),ct.sizeof(limits)))
        if cpu_percent<100:
            rate = (win.DWORD*2)(0x1 | 0x4,cpu_percent*100)  # ENABLE | HARD_CAP
            checked(kernel.SetInformationJobObject(handle,15,ct.byref(rate),ct.sizeof(rate)))
        yield name
    finally:
        kernel.CloseHandle(handle)


def join_worker_job(name):
    if os.name == "nt":
        handle = win.HANDLE(checked(kernel.OpenJobObjectW(1,False,name)))
        try:
            current = win.HANDLE(kernel.GetCurrentProcess())
            checked(kernel.AssignProcessToJobObject(handle,current))
            checked(kernel.SetPriorityClass(current,0x4000))  # BELOW_NORMAL_PRIORITY_CLASS
            kernel.SetErrorMode(0x0001 | 0x0002)  # No modal file / crash dialogs in unattended workers.
        finally:
            kernel.CloseHandle(handle)
    else:
        os.nice(5)


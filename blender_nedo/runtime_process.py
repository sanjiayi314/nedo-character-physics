# SPDX-License-Identifier: Apache-2.0
"""Private subprocess lifecycle for the explicitly invoked managed installer.

There is no process enumeration by name, global kill, shell, or output file. The
caller validates the executable/arguments and redacts complete lines for display.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time


class _Job:
    """Launch suspended; assign to a non-breakaway Windows job before first user code."""

    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w

        self.c, self.w = c, w
        k = c.WinDLL("kernel32", use_last_error=True)
        self.k = k

        def bind(name, result, *args):
            fn = getattr(k, name)
            fn.argtypes, fn.restype = args, result

        class Limits(c.Structure):
            _fields_ = [
                ("process_time", c.c_int64), ("job_time", c.c_int64),
                ("flags", w.DWORD), ("minimum_ws", c.c_size_t), ("maximum_ws", c.c_size_t),
                ("process_limit", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD),
            ]

        class ExtLimits(c.Structure):
            _fields_ = [
                ("basic", Limits), ("io", c.c_uint64 * 6),
                ("process_mem", c.c_size_t), ("job_mem", c.c_size_t),
                ("peak_process_mem", c.c_size_t), ("peak_job_mem", c.c_size_t),
            ]

        class Account(c.Structure):
            _fields_ = [
                ("times", c.c_int64 * 4), ("faults", w.DWORD), ("total", w.DWORD),
                ("active", w.DWORD), ("terminated", w.DWORD),
            ]

        class ThreadEntry(c.Structure):
            _fields_ = [
                ("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("tid", w.DWORD),
                ("owner", w.DWORD), ("base_priority", w.LONG),
                ("delta_priority", w.LONG), ("flags", w.DWORD),
            ]

        self.Account, self.ThreadEntry = Account, ThreadEntry
        bind("CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)
        bind("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD)
        bind("QueryInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p)
        bind("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
        bind("TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
        bind("CreateToolhelp32Snapshot", w.HANDLE, w.DWORD, w.DWORD)
        bind("Thread32First", w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
        bind("Thread32Next", w.BOOL, w.HANDLE, c.POINTER(ThreadEntry))
        bind("OpenThread", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
        bind("GetProcessIdOfThread", w.DWORD, w.HANDLE)
        bind("ResumeThread", w.DWORD, w.HANDLE)
        bind("CloseHandle", w.BOOL, w.HANDLE)
        self.h = k.CreateJobObjectW(None, None)
        self.assigned = False
        if not self.h:
            raise c.WinError(c.get_last_error())
        limits = ExtLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.h, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            k.CloseHandle(self.h)
            raise error

    def attach_and_resume(self, p):
        k, c = self.k, self.c
        if not k.AssignProcessToJobObject(self.h, int(p._handle)):
            raise c.WinError(c.get_last_error())
        self.assigned = True
        # Popen closes its initial THREAD handle. Recover only the owned child's
        # primary thread, while CREATE_SUSPENDED guarantees user code has not run.
        snapshot = k.CreateToolhelp32Snapshot(0x00000004, 0)  # TH32CS_SNAPTHREAD
        if snapshot == c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        try:
            e = self.ThreadEntry()
            e.dwSize = c.sizeof(e)
            ok = k.Thread32First(snapshot, c.byref(e))
            while ok:
                if e.owner == p.pid:
                    th = k.OpenThread(0x0802, False, e.tid)  # QUERY_LIMITED_INFORMATION | SUSPEND_RESUME
                    if not th:
                        raise c.WinError(c.get_last_error())
                    try:
                        if k.GetProcessIdOfThread(th) == p.pid and k.ResumeThread(th) == 1:
                            return
                    finally:
                        k.CloseHandle(th)
                e.dwSize = c.sizeof(e)
                ok = k.Thread32Next(snapshot, c.byref(e))
            raise RuntimeError("Could not resume the owned installer process")
        finally:
            k.CloseHandle(snapshot)

    def close(self):
        k, c = self.k, self.c
        try:
            if self.assigned:
                if not k.TerminateJobObject(self.h, 125):
                    raise c.WinError(c.get_last_error())
                end = time.monotonic() + 5
                info = self.Account()
                while True:
                    if not k.QueryInformationJobObject(self.h, 1, c.byref(info), c.sizeof(info), None):
                        raise c.WinError(c.get_last_error())
                    if info.active == 0:
                        break
                    if time.monotonic() >= end:
                        raise RuntimeError("Could not confirm installer tree exit")
                    time.sleep(0.01)
        finally:
            k.CloseHandle(self.h)


def _drain(pipe, log, tail, failed):
    """Do not reveal the suffix of a truncated (possibly sensitive) long line."""
    buf = bytearray()
    dropping = False
    try:
        while True:
            data = os.read(pipe.fileno(), 4096)
            if not data:
                break
            tail.extend(data)
            if len(tail) > 65536:
                del tail[:-65536]
            pieces = data.split(b"\n")
            for i, piece in enumerate(pieces):
                if not dropping:
                    if len(buf) + len(piece) > 8192:
                        buf.clear()
                        dropping = True
                    else:
                        buf.extend(piece)
                if i != len(pieces) - 1:
                    log("[oversize output omitted]" if dropping else buf.decode("utf-8", "replace").rstrip("\r"))
                    buf.clear()
                    dropping = False
        if dropping:
            log("[oversize output omitted]")
        elif buf:
            log(buf.decode("utf-8", "replace").rstrip("\r"))
    except Exception:
        failed.set()  # No raw child output or callback exception in public errors.


def run_owned(command, *, cwd, env, cancel, timeout, on_output):
    """Return at most 64 KiB of output on success; never log arguments or raw output."""
    if (not isinstance(command, list) or not command or
            not all(isinstance(s, str) and "\0" not in s for s in command) or
            not os.path.isabs(command[0])):
        raise ValueError("Expected a reviewed absolute executable and argument list")
    if cancel.is_set():
        raise InterruptedError("Install cancelled")
    job = _Job() if os.name == "nt" else None
    proc = reader = kq = None
    kq_exited = False
    failed = threading.Event()
    tail = bytearray()
    deadline = time.monotonic() + timeout
    try:
        if job:
            opts = {"creationflags": subprocess.CREATE_NO_WINDOW | 0x00000004}
        else:
            opts = {"start_new_session": True}
            if not all(hasattr(os, attr) for attr in ("waitid", "WNOWAIT", "P_PID")):
                # Some Darwin Python builds expose kqueue but not waitid. Either
                # choice observes (without reaping) our child's exit. This keeps
                # its PID reserved until process-group cleanup is complete.
                import select
                kq = select.kqueue()
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                shell=False, close_fds=True, **opts)
        if job:
            job.attach_and_resume(proc)
        elif kq is not None:
            import select
            try:
                kq.control([select.kevent(proc.pid, filter=select.KQ_FILTER_PROC,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE, fflags=select.KQ_NOTE_EXIT)], 0, 0)
            except ProcessLookupError:
                # A short-lived tool can exit before EV_ADD; Popen has not
                # reaped it, so our process-group number remains reserved.
                kq_exited = True
        reader = threading.Thread(target=_drain, args=(proc.stdout, on_output, tail, failed),
                                  daemon=True, name="nedo-managed-output")
        reader.start()
        while True:
            if cancel.is_set():
                raise InterruptedError("Install cancelled")
            if failed.is_set():
                raise RuntimeError("Installer output could not be collected")
            if job:
                exited = proc.poll() is not None
            elif kq is not None:
                exited = kq_exited or bool(kq.control([], 1, 0))
            else:
                exited = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
            if exited:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Installer stage timed out")
            cancel.wait(0.05)
    finally:
        try:
            if job:
                try:
                    if proc is not None and not job.assigned and proc.poll() is None:
                        proc.kill()  # Never resumed, cannot have spawned user descendants.
                finally:
                    job.close()
            elif proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        finally:
            if kq is not None:
                kq.close()
            if proc is not None:
                try:
                    proc.wait(timeout=10)
                    if reader is not None:
                        reader.join(timeout=5)
                        if reader.is_alive():
                            raise RuntimeError("Owned installer output did not close")
                finally:
                    proc.stdout.close()
    if cancel.is_set():
        raise InterruptedError("Install cancelled")
    if failed.is_set():
        raise RuntimeError("Installer output could not be collected")
    if proc.returncode:
        raise RuntimeError(f"Installer process exited with code {proc.returncode}")
    return bytes(tail).decode("utf-8", "replace")

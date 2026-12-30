"""Multiway search with reads against the current rule, on the v3 bots
(docs/phase9-multiway-search.md, "Match on the v3 bots").

Started by the Windows scheduled task "apai-multiway-v3" with pythonw. Runs from the worktree
apai-work\\multiway (PR #17's commit merged with the v3 commit; git HEAD is logged). In order:

    WAIT     until the raise-reads and human-bots runs are over ("# ALL_DONE" is the last line of
             their four logs), then 5 more minutes
    SMOKE    3 multiway hands; a crash ends the run
    MATCH    multiway_ab.py: the tables soft, mixed and hard at the same time, 1000 multiway hands each
    FULL     ring_vs_bots.py with the search, 50 decks per table: crashes and decision time only
    REPORT   multiway_ab.py --report -> report.log

Everything is in experiments\\multiway-v3, log run.log, last line "# ALL_DONE" or "# FAILED".
Finished stages are skipped on a restart. Copied from run_sharingan.py: env, RAM watchdog, job
objects, retries.
"""

import ctypes
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

WORK = Path(r"F:\项目\poker\apai-work")
REPO = WORK / "multiway"
PYTHON = WORK / "live-suggest" / ".venv" / "Scripts" / "python.exe"
GTOPEN = WORK / "GTOpen"
OUT = WORK / "experiments" / "multiway-v3"
WAIT_LOGS = {
    WORK / "experiments" / folder / f"run-{seed}.log": r"# ALL_DONE\b"
    for folder in ("raise-reads", "human-bots")
    for seed in ("s0", "s10")
}
GIT = r"C:\Program Files\Git\cmd\git.exe"

TABLES = {
    "soft": ["station_v3", "maniac_v3", "passive_v3", "nit_v3", "station_v3"],
    "mixed": ["tag_v3", "lag_v3", "nit_v3", "station_v3", "maniac_v3"],
    "hard": ["tag_v3", "tag_v3", "lag_v3", "lag_v3", "nit_v3"],
}
HANDS = 1000  # multiway hands per table
FULL_DECKS = 50
AB = ["scripts/multiway_ab.py", "--preflop", "ring6-100bb", "--reads", "500", "--no-plain",
      "--iters", "200", "--turn-iters", "200", "--river-iters", "300"]  # fmt: skip
FULL = ["scripts/ring_vs_bots.py", "--preflop", "ring6-100bb", "--hero", "offset", "--multiway-search",
        "--lineups", ";".join(f"{k}={','.join(v)}" for k, v in TABLES.items()),
        "--decks", str(FULL_DECKS), "--seed", "0", "--save-hands", "--resume",
        "--tag", "full", "--out-dir", str(OUT)]  # fmt: skip
SMOKE_TIMEOUT_S = 1800

WAIT_POLL_S = 300
POLLS_PER_NOTE = 12  # one line per hour
SETTLE_S = 300
MAX_FAILS = 5  # in a row without a new checkpoint
RETRY_WAIT_S = 120
LOW_RAM_WAIT_S = 300
CHILD_POLL_S = 15
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateJobObjectW.restype = ctypes.c_void_p
_k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
_k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
_k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_k32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_k32.CloseHandle.argtypes = [ctypes.c_void_p]
_ntdll = ctypes.WinDLL("ntdll")
_ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_ulonglong)
        for n in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _BASIC_LIMIT(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class _EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BASIC_LIMIT),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def new_kill_on_close_job() -> int:
    job = _k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = _EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _k32.SetInformationJobObject(
        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info)
    ):
        err = ctypes.get_last_error()
        _k32.CloseHandle(job)
        raise ctypes.WinError(err)
    return job


def kill_tree(p: subprocess.Popen, job: int) -> None:
    """Kill the run's whole process tree: by PID tree, then everything left in its job."""
    subprocess.call(
        ["taskkill", "/F", "/T", "/PID", str(p.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    _k32.TerminateJobObject(job, 1)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def free_mb() -> int:
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys // (1024 * 1024))


def note(msg: str) -> None:
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(f"# {msg} {datetime.datetime.now().isoformat(timespec='seconds')}\n")


def child_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = str(GTOPEN / ".cuda-nvrtc" / "nvidia" / "cuda_nvrtc" / "bin") + os.pathsep + env["PATH"]
    env["GTOPEN_DIR"] = str(GTOPEN)
    env["GTOPEN_BIN"] = str(GTOPEN / "target" / "release" / "gto-server.exe")
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO / "src")
    return env


def run_once(
    args: list[str], log: str, timeout: float | None = None, stop: threading.Event | None = None
) -> tuple[int, str]:
    """Run one attempt; returns (rc, why) where why is non-empty if this wrapper stopped it."""
    job = new_kill_on_close_job()
    try:
        with open(OUT / log, "a", encoding="utf-8") as f:
            p = subprocess.Popen(
                [str(PYTHON), *args],
                cwd=REPO,
                env=child_env(),
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED,
            )
            try:
                if not _k32.AssignProcessToJobObject(job, int(p._handle)):
                    err = ctypes.get_last_error()
                    p.kill()
                    p.wait()
                    raise ctypes.WinError(err)
                _ntdll.NtResumeProcess(int(p._handle))
                t = time.monotonic()
                lows: list[int] = []
                while p.poll() is None:
                    time.sleep(CHILD_POLL_S)
                    mb = free_mb()
                    lows = (lows + [mb])[-3:]
                    why = ""
                    if mb < 250:
                        why = f"LOW_RAM_SINGLE {mb} MB"
                    elif len(lows) == 3 and all(x < 500 for x in lows):
                        why = f"LOW_RAM_3x {lows} MB"
                    elif timeout and time.monotonic() - t > timeout:
                        why = f"TIMEOUT {timeout:.0f}s"
                    elif stop and stop.is_set():
                        why = "OTHER_ARM_FAILED"
                    if why and p.poll() is None:
                        kill_tree(p, job)
                        p.wait()
                        return p.returncode, why
                return p.returncode, ""
            finally:
                if p.poll() is None:  # wrapper is leaving (exception, Ctrl+C): take the tree down
                    kill_tree(p, job)
                    p.wait()
    finally:
        _k32.TerminateJobObject(job, 1)  # sweep anything the run left behind (e.g. an orphaned gto-server)
        _k32.CloseHandle(job)


def last_line(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return f"unreadable: {e}"
    return next((x.strip() for x in reversed(lines) if x.strip()), "")


def tests_done() -> bool:
    return all(re.match(pattern, last_line(p)) for p, pattern in WAIT_LOGS.items())


def wait_for_tests() -> None:
    polls = 0
    while True:
        if tests_done():
            note(f"earlier tests are over, settling {SETTLE_S}s")
            time.sleep(SETTLE_S)
            if tests_done():  # not restarted meanwhile
                return
        if polls % POLLS_PER_NOTE == 0:
            note("WAITING " + " | ".join(f"{p.parent.name}/{p.name}: {last_line(p)[:60]}" for p in WAIT_LOGS))
        polls += 1
        time.sleep(WAIT_POLL_S)


def table_args(name: str, hands: int, seed: int, out: str) -> list[str]:
    return [*AB, "--bots", ",".join(TABLES[name]), "--seed", str(seed), "--hands", str(hands),
            "--resume", "--out", str(OUT / out)]  # fmt: skip


def saved(name: str) -> tuple[int, int]:
    """Decks and multiway hands in a table's result file: what --resume continues from."""
    decks = hands = 0
    try:
        lines = (OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0, 0
    for line in lines:
        try:
            hands += len(json.loads(line)["hands"])
        except ValueError:
            break
        decks += 1
    return decks, hands


def table_done(name: str) -> bool:
    return saved(name)[1] >= HANDS


def full_done() -> bool:
    try:
        return "pooled" in json.loads((OUT / "full.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def full_saved() -> int:
    return sum(p.read_text(encoding="utf-8").count("\n") for p in OUT.glob("full.*.hands.jsonl"))


def smoke_ok() -> bool:
    if (OUT / "smoke.ok").exists():
        return True
    while True:
        (OUT / "smoke.jsonl").unlink(missing_ok=True)
        note("SMOKE start")
        args = table_args("soft", 3, 990, "smoke.jsonl")
        rc, why = run_once(args, "smoke.log", timeout=SMOKE_TIMEOUT_S)
        note(f"SMOKE exit rc={rc}{' STOPPED:' + why if why else ''}")
        if why.startswith("LOW_RAM"):
            time.sleep(LOW_RAM_WAIT_S)
            continue
        if rc == 0 and not why and saved("smoke")[1] >= 3:
            (OUT / "smoke.ok").touch()
            return True
        return False


def play(tag: str, args: list[str], done, progress, stop: threading.Event) -> None:
    """One run until it is finished; sets ``stop`` when it gives up."""
    fails = 0
    while not done() and not stop.is_set():
        before = progress()
        note(f"{tag} start (saved {before}, fails in a row {fails}): {' '.join(args)}")
        t = time.time()
        try:
            rc, why = run_once(args, f"{tag}.log", stop=stop)
        except OSError as e:
            rc, why = -1, ""
            note(f"{tag} error {e}")
        after = progress()
        note(
            f"{tag} exit rc={rc} wall={time.time() - t:.0f}s saved {after}{' STOPPED:' + why if why else ''}"
        )
        if done() or stop.is_set():
            break
        if why:
            time.sleep(LOW_RAM_WAIT_S)
            continue
        fails = 0 if after > before else fails + 1
        if fails >= MAX_FAILS:
            note(f"{tag} GIVING_UP after {fails} failures without progress")
            stop.set()
            break
        time.sleep(RETRY_WAIT_S)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    note(f"started pid={os.getpid()}")
    try:
        head = subprocess.run(
            [GIT, "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        note(f"multiway git HEAD {head.stdout.strip()}")
    except OSError as e:
        note(f"multiway HEAD unknown ({e})")

    wait_for_tests()
    if not smoke_ok():
        note("FAILED")
        return 1

    stop = threading.Event()
    arms = [
        threading.Thread(
            target=play,
            args=(k, table_args(k, HANDS, 0, f"{k}.jsonl"), partial(table_done, k), partial(saved, k), stop),
        )
        for k in TABLES
    ]
    for a in arms:
        a.start()
    for a in arms:
        a.join()
    if not all(table_done(k) for k in TABLES):
        note("FAILED")
        return 1

    (OUT / "report.log").unlink(missing_ok=True)
    files = [str(OUT / f"{k}.jsonl") for k in TABLES]
    rc, why = run_once(["scripts/multiway_ab.py", "--report", *files], "report.log")
    note(f"report exit rc={rc}{' STOPPED:' + why if why else ''}")
    bad = bool(rc or why)
    play("full", FULL, full_done, full_saved, stop)
    bad = bad or not full_done()
    note("FAILED" if bad else "ALL_DONE")
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # pythonw has no console: leave the reason in run.log
        note(f"FAILED {type(e).__name__}: {e}")
        raise

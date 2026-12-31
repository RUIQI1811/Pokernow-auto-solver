"""How the long runs on Ruiqi's PC are doing: tasks, logs, GPU. Only looks; starts, stops and kills nothing.

python scripts/pc/status.py [part of a task or experiment name]
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

EXPERIMENTS = Path(r"F:\项目\poker\apai-work\experiments")
RESULTS = {"0": "ended by itself", "267009": "running", "267014": "stopped by schtasks /end"}
SHOWN = 8  # the newest tasks and logs, unless a name is given
TROUBLE = re.compile(r"LOW_RAM|GIVING_UP|FAILED|failures|Traceback|Error|again right after a restart")


def tasks(table: str) -> list[tuple[str, str, str, str]]:
    """(name, state, last run, last result) of the apai tasks in ``schtasks /query /fo csv /v``. By column
    number: the headings are in the language of Windows."""
    rows = [r for r in csv.reader(io.StringIO(table)) if len(r) > 6 and r[1].startswith("\\apai-")]
    return [(r[1].lstrip("\\"), r[3], r[5], RESULTS.get(r[6], f"result {r[6]}")) for r in rows]


def log_state(text: str) -> str:
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        return "empty"
    if re.match(r"# ALL_DONE(?! with failures)", lines[-1]):
        return "finished"
    trouble = [x for x in lines[-20:] if TROUBLE.search(x)]
    return f"NOT finished, last line: {lines[-1][:150]}" + (
        f"\n    trouble: {trouble[-1][:150]}" if trouble else ""
    )


def gpu_state(status: dict) -> str:
    if status.get("gpu"):
        return "on the GPU"
    return (
        f"ON THE CPU, about 3 times slower ({status.get('gpu_note')}). It restarts itself before the next solve, at most "
        "every 10 minutes. If it stays: something else holds the GPU (a game?). When that is over, with Ruiqi's yes: "
        "schtasks /end /tn <task>, then /run; it resumes"
    )


def servers(tasklist: str, netstat: str) -> dict[int, int]:
    """Port by PID of every gto-server. One of them is live's."""
    pids = {int(r[1]) for r in csv.reader(io.StringIO(tasklist)) if len(r) > 1 and r[1].isdigit()}
    found = re.findall(r"^\s*TCP\s+\S+:(\d+)\s+\S+:0\s+\S+\s+(\d+)\s*$", netstat, re.M)
    return {int(pid): int(port) for port, pid in found if int(pid) in pids}


def ask(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, encoding="oem", errors="replace").stdout


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1].removeprefix("apai-") if len(sys.argv) > 1 else ""
    found = [t for t in tasks(ask("schtasks", "/query", "/fo", "csv", "/v")) if what in t[0]]
    newest_first = sorted(found, key=lambda t: [int(x) for x in re.findall(r"\d+", t[2])], reverse=True)
    for name, state, last, result in newest_first[: None if what else SHOWN]:
        print(f"task {name}: {state}, last run {last}, {result}")
    logs = [p for p in EXPERIMENTS.glob("*/run*.log") if what in p.parent.name or not what]
    for p in sorted(logs, key=lambda p: p.stat().st_mtime)[-SHOWN:]:
        newest = max(f.stat().st_mtime for f in p.parent.iterdir())
        print(f"{p.parent.name}/{p.name}: {log_state(p.read_text(encoding='utf-8', errors='replace'))}")
        print(f"    folder last written {dt.datetime.fromtimestamp(newest):%m-%d %H:%M}")
    listing = ask("tasklist", "/fi", "imagename eq gto-server.exe", "/fo", "csv", "/nh")
    running = servers(listing, ask("netstat", "-ano", "-p", "tcp"))
    if not running:
        print("no gto-server is running, live's included")
    for pid, port in running.items():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
                print(f"gto-server PID {pid}: {gpu_state(json.loads(r.read()))}")
        except (OSError, ValueError) as e:
            print(f"gto-server PID {pid}: no answer ({e})")
    print(ask("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv").strip())


if __name__ == "__main__":
    main()

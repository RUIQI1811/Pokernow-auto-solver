"""Self-check of run_multiway_v3.py with fake logs in a temp folder. Starts no solver and no match.

python test_run_multiway_v3.py
"""

import json
import tempfile
import time
from pathlib import Path

import run_multiway_v3 as w

REAL = dict(w.WAIT_LOGS)
TMP = Path(tempfile.mkdtemp(prefix="run_multiway_v3_test_"))
calls = []


def fresh(name, last="# ALL_DONE 2026-12-26T20:00:00\n"):
    w.OUT = TMP / name
    w.OUT.mkdir()
    w.WAIT_LOGS = {w.OUT / f"wait{i}.log": pat for i, pat in enumerate(REAL.values())}
    for i, p in enumerate(w.WAIT_LOGS):
        p.write_text("# started\n" + (last if i == 0 else "# ALL_DONE 2026\n"), encoding="utf-8")
    calls.clear()


def save(name, hands, tail=""):
    with open(w.OUT / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"deck": 0, "dealt": 6, "hands": [{}] * hands}) + "\n" + tail)


def fake(table_hands, smoke_hands=3):
    def run_once(args, log, timeout=None, stop=None):
        calls.append(log)
        name = log[:-4]
        if name == "smoke":
            save("smoke", smoke_hands)
        elif name in w.TABLES:
            save(name, table_hands)
        elif name == "full":
            (w.OUT / "full.json").write_text(json.dumps({"pooled": {}}), encoding="utf-8")
        return 0, ""

    return run_once


def log():
    return (w.OUT / "run.log").read_text(encoding="utf-8")


w.time = type(
    "T", (), {"sleep": staticmethod(lambda s: None), "time": time.time, "monotonic": time.monotonic}
)
assert len(REAL) == 4
for i, (last, over) in enumerate([("# FAILED x\n", False), ("# WAITING\n", False), ("# ALL_DONE\n", True)]):
    fresh(f"wait{i}", last)
    assert w.tests_done() == over, last

fresh("good")
w.run_once = fake(400)  # three starts per table
assert w.main() == 0 and log().splitlines()[-1].startswith("# ALL_DONE "), log()
assert calls[0] == "smoke.log" and calls[-2:] == ["report.log", "full.log"], calls
assert sorted(calls[1:-2]) == sorted(["soft.log", "mixed.log", "hard.log"] * 3), calls
calls.clear()
assert w.main() == 0 and calls == ["report.log"], calls  # a restart plays nothing again

fresh("torn")
save("soft", 5, tail='{"deck": 1, "ha')
assert w.saved("soft") == (1, 5)

fresh("no smoke")
w.run_once = fake(400, smoke_hands=0)
assert w.main() == 1 and calls == ["smoke.log"] and log().splitlines()[-1].startswith("# FAILED")

fresh("stuck")
w.run_once = lambda args, log, timeout=None, stop=None: (
    (save("smoke", 3), (0, ""))[1] if log == "smoke.log" else (1, "")
)
assert w.main() == 1 and "GIVING_UP" in log() and log().splitlines()[-1].startswith("# FAILED"), log()
print("ok")

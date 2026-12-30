"""Does the river read cost chips? (docs/phase12-low-variance-compare.md, "Test: the river without the read")

Started by the Windows scheduled tasks "apai-river-reads-s20" and "apai-river-reads-s30" with pythonw, as
``run_river_reads.py s20`` / ``s30``. Lies next to run_human_bots.py in apai-work and borrows everything from
it (resume, retries, RAM watchdog, job objects, log format); only the run is different: the live settings on
the _v3 bots, on new decks, with ``--river-replays``. Code: worktree apai-work\\river-reads. Results and
run-sN.log are in experiments\\river-reads; the last line is "# ALL_DONE". ``s990`` is a smoke run of minutes.
"""

import sys

import run_human_bots as base

base.REPO = base.WORK / "river-reads"
base.OUT = base.WORK / "experiments" / "river-reads"
base.LOG = base.OUT / "run.log"
base.BASE[base.BASE.index("--out-dir") + 1] = str(base.OUT)
base.finished.__defaults__ = (base.OUT,)
base.wait_for_queue = lambda seed: None  # nothing of ours to wait for

SMOKE = 990
base.SEEDS = (20, 30, SMOKE)
LIVE = ["--opponents", base.OPPONENTS_V3, *base.LIVE, "--river-replays", "6"]
base.RUNS = [(f"T3-s{seed}", seed, LIVE) for seed in (20, 30)]
base.RUNS += [
    (f"T3-s{SMOKE}", SMOKE, ["--opponents", "maniac_v3", *base.LIVE, "--river-replays", "6",
                             "--decks", "20", "--first-read", "10"])
]  # fmt: skip

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("which seed? s20, s30 or s990")
    sys.exit(base.main())

"""Does the trained read beat the live one? (docs/phase13-trained-read.md, "Match (decided before running)")

Started by the Windows scheduled tasks "apai-trained-read-s50" and "apai-trained-read-s60" with pythonw, as
``run_trained_read.py s50`` / ``s60``, side by side. Lies next to run_human_bots.py in apai-work and borrows
everything from it, like run_jam_guard.py. Each seed plays arm A (live with the river jam guard), then arm B (the
trained read), against the six _v3 bots. Code: worktree apai-work\\trained-read. Results and run-sN.log are in
experiments\\trained-read; the last line is "# ALL_DONE". ``s993`` is a smoke run of both arms.
"""

import sys

import run_human_bots as base

base.REPO = base.WORK / "trained-read"
base.OUT = base.WORK / "experiments" / "trained-read"
base.LOG = base.OUT / "run.log"
base.BASE[base.BASE.index("--out-dir") + 1] = str(base.OUT)
base.finished.__defaults__ = (base.OUT,)
base.wait_for_queue = lambda seed: None  # nothing of ours to wait for

SMOKE = 993
ARMS = {
    "A": [*base.LIVE, "--river-jam-guard", "0.9"],
    "B": ["--agent", "trained", "--trust", "0.75"],
}
base.SEEDS = (50, 60, SMOKE)
base.RUNS = [
    (f"{arm}-s{seed}", seed, ["--opponents", base.OPPONENTS_V3, *flags])
    for seed in (50, 60)
    for arm, flags in ARMS.items()
]
base.RUNS += [
    (f"{arm}-s{SMOKE}", SMOKE, ["--opponents", "station_v3", *f, "--decks", "40"]) for arm, f in ARMS.items()
]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("which seed? s50, s60 or s993")
    sys.exit(base.main())

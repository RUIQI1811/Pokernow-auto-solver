"""Does the read that starts at GTO beat the live one? (docs/phase14-gto-start.md, "Match (decided before running)")

Started by the Windows scheduled tasks "apai-gto-start-s70" and "apai-gto-start-s80" with pythonw, as
``run_gto_start.py s70`` / ``s80``, side by side. Lies next to run_human_bots.py in apai-work and borrows everything from it,
like run_trained_read.py. Each seed plays arm A (live), then arm B (the read that starts at GTO): s70 against the six _v3
bots, s80 against three bots with odd habits and three that change them every 250 hands. Code: worktree
apai-work\\gto-start. Results and run-sN.log are in experiments\\gto-start; the last line is "# ALL_DONE". ``s995`` is a
smoke run of both arms.
"""

import sys

import run_human_bots as base

base.REPO = base.WORK / "gto-start"
base.OUT = base.WORK / "experiments" / "gto-start"
base.LOG = base.OUT / "run.log"
base.BASE[base.BASE.index("--out-dir") + 1] = str(base.OUT)
base.finished.__defaults__ = (base.OUT,)
base.wait_for_queue = lambda seed: None  # nothing of ours to wait for

SMOKE = 995
READ = ["--agent", "trained", "--trust", "0.75"]
ARMS = {
    "A": [*READ, "--trust-ramp", "200"],
    "B": [*READ, "--read-start", "gto", "--read-half-life", "200"],
}
OPPONENTS = {70: base.OPPONENTS_V3, 80: "odd1,odd2,odd3,shift4,shift5,shift6"}
base.SEEDS = (*OPPONENTS, SMOKE)
base.RUNS = [
    (f"{arm}-s{seed}", seed, ["--opponents", bots, *flags])
    for seed, bots in OPPONENTS.items()
    for arm, flags in ARMS.items()
]
base.RUNS += [
    (f"{arm}-s{SMOKE}", SMOKE, ["--opponents", "shift4", *f, "--decks", "40"]) for arm, f in ARMS.items()
]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("which seed? s70, s80 or s995")
    sys.exit(base.main())

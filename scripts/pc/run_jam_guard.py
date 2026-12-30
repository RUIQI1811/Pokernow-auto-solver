"""Does the river jam guard earn chips on new decks? (docs/phase12-low-variance-compare.md, "Test: the jam guard")

Started by the Windows scheduled tasks "apai-jam-guard-s40" and "apai-jam-guard-s43" with pythonw, as
``run_jam_guard.py s40`` / ``s43``, side by side: each plays three of the six _v3 bots. Lies next to
run_human_bots.py in apai-work and borrows everything from it, like run_river_reads.py. The match itself is
live; its rivers are replayed by live, gto and guard. Code: worktree apai-work\\river-reads. Results and
run-sN.log are in experiments\\jam-guard; the last line is "# ALL_DONE". ``s992`` is a smoke run of minutes.
"""

import sys

import run_human_bots as base

base.REPO = base.WORK / "river-reads"
base.OUT = base.WORK / "experiments" / "jam-guard"
base.LOG = base.OUT / "run.log"
base.BASE[base.BASE.index("--out-dir") + 1] = str(base.OUT)
base.finished.__defaults__ = (base.OUT,)
base.wait_for_queue = lambda seed: None  # nothing of ours to wait for

SMOKE = 992
BOTS = {40: "nit_v3,tag_v3,lag_v3", 43: "station_v3,maniac_v3,passive_v3", SMOKE: "maniac_v3"}
REPLAYS = ["--river-replays", "6", "--river-arms", "live,gto,guard"]
base.SEEDS = tuple(BOTS)
base.RUNS = [(f"J3-s{s}", s, ["--opponents", bots, *base.LIVE, *REPLAYS]) for s, bots in BOTS.items()]
base.RUNS[-1][2].extend(["--decks", "100", "--first-read", "10"])

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("which seed? s40, s43 or s992")
    sys.exit(base.main())

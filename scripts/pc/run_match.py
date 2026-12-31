"""Play a planned heads-up match on Ruiqi's PC: both arms of a plan (apai.eval.plans) on one of its seeds.

Lies next to run_human_bots.py in apai-work, which brings the RAM watchdog, retries, --resume, the environment and the
hidden windows. To set up a match:

1. Add its ``Plan`` with ``change``, commit, and check the commit out in a worktree of its own, ``apai-work\\<plan>``:
   a task that resumes would pick up new code from a shared one. Never ``live-suggest``.
2. Copy this file to apai-work and create one task per seed, ``apai-<plan>-s<seed>``, that starts
   ``pythonw run_match.py <plan> s<seed>`` (apai-multiway-v3.xml is an example).
3. ``run_match.py <plan> s900`` is a try-out of minutes. Then ask Ruiqi before the real start: the GPU may be in use.

One seed after the other: side by side they share the GPU and each takes twice as long. Results are in
experiments\\<plan>, the last line of run-s<seed>.log is "# ALL_DONE". scripts/pc/status.py shows how far it is.
"""

import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not argv[1].removeprefix("s").isdigit():
        raise SystemExit("run_match.py <plan> s<seed>")
    import run_human_bots as base

    name, seed = argv[0], int(argv[1].removeprefix("s"))
    base.REPO = base.WORK / name
    sys.path.insert(0, str(base.REPO / "src"))  # the plan as committed with the code it runs
    from apai.eval.plans import PLANS, SMOKE_SEEDS

    if name not in PLANS or seed not in {*PLANS[name].seeds, *SMOKE_SEEDS}:
        raise SystemExit(f"{name} s{seed} is not planned in {base.REPO}")
    plan = PLANS[name]
    base.OUT = base.WORK / "experiments" / name
    base.LOG = base.OUT / "run.log"
    base.BASE[base.BASE.index("--out-dir") + 1] = str(base.OUT)
    base.finished.__defaults__ = (base.OUT,)
    base.wait_for_queue = lambda seed: None  # only the older matches queued up
    base.SEEDS = (seed,)
    small = ["--decks", "20"] if seed in SMOKE_SEEDS else []
    base.RUNS = [
        (f"{arm}-s{seed}", seed, ["--opponents", ",".join(plan.bots), "--plan", name, *flags, *small])
        for arm, flags in plan.arms().items()
    ]
    sys.argv = [sys.argv[0], f"s{seed}"]
    return base.main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

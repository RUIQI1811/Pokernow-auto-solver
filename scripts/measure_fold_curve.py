"""How often does each rule bot really fold to each bet size?

The bot plays heads-up against a bot that opens postflop betting with random sizes, 8% to
400% of the pot. Only the public histories are used. Prints fold shares by size faced.

``--check``: how well does a read predict the folds at sizes it hardly saw? Each bot's read is
built from a match against tree-like sizes (1/3, 2/3, 3/4 pot, a few jams) and scored on its
answers to the random sizes, for the flat read (live today), the size buckets with a prior
(``--size-buckets --size-prior 10``) and the fold curve.

  python scripts/measure_fold_curve.py --hands 4000 [--check]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from apai.agents.offset_gto import ReadTracker
from apai.agents.rule_based import RuleAgent
from apai.env import TableConfig
from apai.env.table import Table
from apai.features.decisions import FOLD
from apai.features.roles import role_actions, sized
from apai.modeling.fold_curve import FoldCurve, pot_odds

BOTS = ["nit", "tag", "lag", "station", "maniac", "passive"]
SIZES = [0.08, 0.2, 0.33, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]


TREE_SIZES = [0.33] * 6 + [0.66] * 4 + [0.75] * 3 + [4.0]  # about what our agent bets


def read_errors(args: tuple) -> list[tuple[str, int, str, float, float]]:
    """(bot, hands, read, size, predicted fold) rows for one bot, predictions averaged over the
    test answers at that size."""
    bot, hands_list, seed, test = args
    table = Table(TableConfig(n_players=2, starting_stack=400))
    me, opp = (
        RuleAgent(bot, name="me", seed=seed, samples=80),
        RuleAgent("lag", name="opp", seed=seed + 1, samples=80),
    )
    opp.bet_sizes = TREE_SIZES
    reads = {
        "flat": ReadTracker("me", refresh=1),
        "buckets": ReadTracker("me", refresh=1, by_size=True, size_prior=10),
        "curve": ReadTracker("me", refresh=1, fold_curve=True),
    }
    out = []
    for h in range(max(hands_list)):
        hist = table.play_hand([me, opp] if h % 2 else [opp, me], deck_seed=seed * 100_003 + h, button=0)
        for t in reads.values():
            t.observe(hist)
        if h + 1 not in hands_list:
            continue
        for name, t in reads.items():
            flat, sized_read = t.targets(), t.sized_targets()
            by_size = defaultdict(list)
            for street, role, facing, _ in test:
                if name == "curve":
                    p = sized_read(street, role, "facing_bet", facing)
                else:
                    p = flat(street, role, sized("facing_bet", facing) if name == "buckets" else "facing_bet")
                if p is not None:
                    by_size[size_index(facing)].append(p[FOLD])
            out += [(bot, h + 1, name, i, float(np.mean(v))) for i, v in by_size.items()]
    return out


def size_index(facing: float) -> int:
    edges = [math.sqrt(x * y) for x, y in zip(SIZES, SIZES[1:], strict=False)]
    return int(np.digitize(facing, edges))


def check(data: dict, workers: int, seeds: int = 4) -> None:
    hands_list = (100, 300, 1000)
    real = {}
    for bot, rows in data.items():
        for i in range(len(SIZES)):
            hit = [r[3] == FOLD for r in rows if size_index(r[2]) == i]
            real[bot, i] = float(np.mean(hit)) if hit else math.nan
    jobs = [(b, hands_list, 1000 + s, data[b][:3000]) for b in data for s in range(seeds)]
    with Pool(workers) as p:
        rows = [r for part in p.map(read_errors, jobs) for r in part]
    print("\nmean |predicted - real| fold share, all bots, by size faced")
    print(" " * 20 + "".join(f"{s:>7.0%}" for s in SIZES) + "    all")
    for hands in hands_list:
        for name in ("flat", "buckets", "curve"):
            err = [
                np.nanmean(
                    [abs(p - real[b, i]) for b, h, n, i, p in rows if (h, n, i) == (hands, name, j)]
                    or [math.nan]
                )
                for j in range(len(SIZES))
            ]
            print(
                f"{hands:>5} hands {name:<8}"
                + "".join(f"{e:>7.0%}" for e in err)
                + f"{np.nanmean(err):>7.1%}"
            )


def play(args: tuple) -> tuple[str, list[tuple[str, str, float, int]]]:
    """(bot, [(street, role, size faced, label)]) for its answers to a first bet."""
    bot, hands, seed = args
    table = Table(TableConfig(n_players=2, starting_stack=1000))
    me, opp = (
        RuleAgent(bot, name="me", seed=seed, samples=80),
        RuleAgent("lag", name="opp", seed=seed + 1, samples=80),
    )
    opp.bet_sizes = SIZES
    out = []
    for h in range(hands):
        hist = table.play_hand([me, opp] if h % 2 else [opp, me], deck_seed=seed * 100_003 + h, button=0)
        for r in role_actions(hist.public_view()):
            if r.player == "me" and r.situation == "facing_bet":
                out.append((r.street, r.role, r.facing, r.label))
    return bot, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=4000, help="per bot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help='"_v2" for the bots that fold more')
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true", help="score reads on sizes they hardly saw")
    a = ap.parse_args()
    data: dict[str, list] = defaultdict(list)
    parts = 4
    jobs = [(b + a.suffix, a.hands // parts, a.seed + 31 * k) for b in BOTS for k in range(parts)]
    with Pool(a.workers) as p:
        for bot, rows in p.imap_unordered(play, jobs):
            data[bot] += rows
    edges = [math.sqrt(x * y) for x, y in zip(SIZES, SIZES[1:], strict=False)]
    print("folds by size faced (share, chances)\n" + " " * 11 + "".join(f"{s:>11.0%}" for s in SIZES))
    for bot, rows in data.items():
        k = np.digitize([r[2] for r in rows], edges)
        f = np.array([r[3] == FOLD for r in rows])
        cells = [
            f"{f[k == i].mean():.0%} ({(k == i).sum()})" if (k == i).any() else "-" for i in range(len(SIZES))
        ]
        faced: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for street, role, size, label in rows:
            c = faced[street, role, "facing_bet"][pot_odds(size)]
            c[0] += label == FOLD
            c[1] += 1
        slope = FoldCurve.fit(faced).slope
        print(f"{bot:<11}" + "".join(f"{c:>11}" for c in cells) + f"  slope {slope:.2f}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    if a.check:
        check(data, a.workers)


if __name__ == "__main__":
    main()

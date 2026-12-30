"""Probe: what does it cost to answer an off-tree bet with the reply to the nearest tree size?

Live maps every opponent bet to the closest size in the solved tree (75% or all-in on the
river), so an 8% bet is answered as if it were 75%. Same river spots as
``probe_dynamic_size.py``. The villain (OOP) leads for a size; the exact reply comes from a
tree that has this size, the mapped reply from the live tree. Loss = EV given up against the
range that leads for this size, using the exact tree's per-action EVs (villain's play after a
raise is the exact tree's), in % of the river pot, over the hands that face the bet.

  GTOPEN_BIN=... python scripts/probe_offsize_reply.py --boards 20 --out probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from probe_dynamic_size import DECK, IP, OOP, River

from apai.solvers.gtopen import GTOpenServer
from apai.solvers.postflop import TURN_RIVER_TREE, StreetSolve

SIZES = [8, 15, 25, 33, 50, 100, 125, 150, 200]


def reply(river: River, size: float, all_in: float) -> dict | None:
    """IP's strategy and EVs facing an OOP lead of the tree size nearest ``size`` (% pot)."""
    root = river.c.node([])
    leads = {i: a["amount"] / river.pot * 100 for i, a in enumerate(root["actions"]) if a["kind"] != "check"}
    i = min(leads, key=lambda j: abs(math.log(leads[j] / size)))
    n = river.c.node([("action", i)])
    kinds = [a["kind"] for a in n["actions"]]
    group = [0 if k == "fold" else 1 if k == "call" else 2 for k in kinds]
    out = {}
    for h in n["players"][1]["hands"]:
        s = np.zeros(3)
        for g, p in zip(group, h["strategy"], strict=True):
            s[g] += p
        # a raise is worth its best size (the exact tree may offer a normal raise and all-in)
        evs = [
            max((e for g2, e in zip(group, h["evs"], strict=True) if g2 == g), default=-1e9) for g in range(3)
        ]
        out[h["combo"]] = (s, np.array(evs), h["weight"] * h["reach"] * h["valid"])
    return {
        "size": leads[i],
        "lead": sum(h["weight"] * h["reach"] * h["strategy"][i] for h in root["players"][0]["hands"])
        / sum(h["weight"] * h["reach"] for h in root["players"][0]["hands"]),
        "hands": out,
    }


def spot(args) -> dict | None:
    seed, spr = args
    board = random.Random(seed).sample(DECK, 5)
    with GTOpenServer(threads=1) as c:
        ts = StreetSolve.solve(c, board[:4], OOP, IP, 10.0, 10.0 * spr, TURN_RIVER_TREE, 200)
        path = (("action", 0), ("action", 1), ("action", 1))
        put = ts.node(path)["put"][0] - ts.root_put[0]
        ranges = ts.ranges_after(path + (("card", board[4]),), board)
        if ranges is None:
            return None
        pot, stack = 10.0 + 2 * put, 10.0 * spr - put
        r = River(c, board, ranges, pot, stack, hero=0)  # hero only names whose sizes change
        r.solve([75])
        live = {s: reply(r, s, stack / pot * 100) for s in SIZES}
        out = {}
        for s in SIZES:
            r.solve([s])
            exact = reply(r, s, stack / pot * 100)
            loss = fold_e = fold_m = tot = 0.0
            for combo, (se, ev, w) in exact["hands"].items():
                sm = live[s]["hands"][combo][0].copy()
                if ev[2] < -1e8:  # no raise in the exact tree here: it becomes a call
                    sm = np.array([sm[0], sm[1] + sm[2], 0.0])
                    ev = np.array([ev[0], ev[1], 0.0])
                loss += w * float((se - sm) @ ev)
                fold_e, fold_m, tot = fold_e + w * se[0], fold_m + w * sm[0], tot + w
            out[s] = {
                "answered_as": live[s]["size"],
                "lead": exact["lead"],
                "fold_exact": fold_e / tot,
                "fold_mapped": fold_m / tot,
                "loss_pct_pot": loss / tot / pot * 100,
            }
    return {"board": "".join(board), "pot": pot, "stack": stack, "sizes": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, default=20)
    ap.add_argument("--spr", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for r in ex.map(spot, [(a.seed + i, a.spr) for i in range(a.boards)]) if r]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("bet  answered as  fold exact  fold mapped  loss % of pot (mean, max) when it is bet")
    for s in SIZES:
        x = [r["sizes"][s] for r in rows if r["sizes"][s]["lead"] > 0.002]
        if x:
            m = lambda k: np.mean([y[k] for y in x])  # noqa: B023, E731
            print(
                f"{s:>3}%  {m('answered_as'):>8.0f}%  {m('fold_exact'):>9.0%}  {m('fold_mapped'):>10.0%}"
                f"  {m('loss_pct_pot'):>8.1f} {max(y['loss_pct_pot'] for y in x):>6.1f}   ({len(x)} rivers)"
            )


if __name__ == "__main__":
    main()

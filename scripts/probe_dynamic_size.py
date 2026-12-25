"""Probe: what is a free ("dynamic") bet size worth to us, before building anything?

River spots with ranges that come out of a real turn solve (OOP checks, IP bets, OOP calls).
For each spot only the hero's river bet sizes change; the villain keeps the live tree's
sizes. All EVs are the hero's at the river root, in % of the river pot.

* gto: the villain is free (equilibrium). Live menu (75% + all-in) against the best single
  size + all-in and a dense menu.
* read: the villain folds a known share to a 75% bet and folds more to bigger bets, along a
  curve like the rule bots' (``TRUE_SLOPE``). The hero solves against a flat read (same fold
  share at every size, what live locks today) or a curve read whose slope is only the prior's
  (``--fold-curve`` before it has learned this villain's slope), at live's top trust, and takes
  the size with the best EV under that belief. The strategy is then scored against the true
  villain, who folds his weakest hands. Scoring is done in this script, not by the solver.

  GTOPEN_BIN=... python scripts/probe_dynamic_size.py --boards 12 --out probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from phevaluator import evaluate_cards

from apai.modeling.fold_curve import SLOPE, FoldCurve
from apai.solvers.gtopen import GTOpenServer, PostflopSpot, StreetSizes
from apai.solvers.locking import apply_locks, villain_nodes
from apai.solvers.postflop import TURN_RIVER_TREE, StreetSolve

GRID = [8, 20, 33, 50, 75, 100, 150]
LIVE = (75,)
# wide heads-up single-raised-pot ranges (button raise, big blind call)
IP = "22+,A2s+,K2s+,Q2s+,J4s+,T6s+,96s+,85s+,75s+,64s+,54s,A2o+,K5o+,Q8o+,J8o+,T8o+,98o"
OOP = "22-99,A2s-A9s,K2s-KTs,Q4s-QJs,J6s+,T6s+,96s+,85s+,74s+,64s+,53s+,A2o-ATo,K7o-KQo,Q8o+,J8o+,T8o+,98o"
RAISE = 0.05  # villain's raise share facing a bet, every read
FOLDS = (0.25, 0.5)  # villain's fold share facing a 75% bet
TRUST = 0.6  # live's top trust (restricted Nash response)
TRUE_SLOPE = 1.3  # rule bots: 1.1 to 1.5 (scripts/measure_fold_curve.py)
BELIEFS = {"flat": None, "curve": SLOPE}
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def fold_share(f75: float, size: float, slope: float | None) -> float:
    """Fold share facing a bet of ``size`` pots; ``slope`` None: the same at every size."""
    if slope is None:
        return f75
    level = math.log(f75 / (1 - f75))
    return min(FoldCurve({}, level, slope).fold((), size), 1 - RAISE)


def hero_ev(client, hero: int, pot: float) -> float:
    hands = client.node([])["players"][hero]["hands"]
    w = np.array([h["weight"] * h["reach"] * h["valid"] for h in hands])
    return float((w * np.array([h["ev"] for h in hands])).sum() / w.sum() / pot * 100)


class River:
    def __init__(self, client, board, ranges, pot, stack, hero):
        self.c, self.board, self.ranges = client, board, ranges
        self.pot, self.stack, self.hero = pot, stack, hero

    def solve(self, sizes) -> None:
        """Equilibrium with these hero bet sizes (all-in always there), to 0.05% of the pot."""
        both = [[StreetSizes([75], [100])] * 3, [StreetSizes([75], [100])] * 3]
        both[self.hero] = [StreetSizes(list(sizes), [100])] * 3
        self.c.build_spot(
            PostflopSpot(
                "".join(self.board), *self.ranges, self.pot, self.stack, oop=both[0], ip=both[1], max_raises=2
            )
        )
        self.c.solve(3000, 0.05)

    def gto(self, sizes) -> float:
        self.solve(sizes)
        return hero_ev(self.c, self.hero, self.pot)

    def lock(self, nodes, f75: float, slope: float | None) -> None:
        for nd in nodes:  # one call per node: the target depends on the size faced
            situation, _, pct = nd.cell[2].partition("@")
            target = None
            if situation == "facing_bet":
                f = fold_share(f75, self.faced(nd.path), slope)
                target = np.array([f, 1 - RAISE - f, RAISE])
            apply_locks(self.c, [nd], lambda *_, t=target: t, check=0)

    def faced(self, path) -> float:
        put = self.c.node(list(path))["put"]
        h, v = put[self.hero], put[1 - self.hero]
        return (h - v) / (2 * v)

    def score(self, folds=None) -> float:
        """Hero EV (% of pot) of the solved hero strategy. ``folds(size)``: the villain's fold
        share facing the hero's first bet (weakest hands fold, strongest RAISE raise); None:
        the villain as solved."""
        root = self.c.node([])
        combos = [[h["combo"] for h in root["players"][p]["hands"]] for p in (0, 1)]
        me, he = self.hero, 1 - self.hero
        power = [np.array([-evaluate_cards(x[:2], x[2:], *self.board) for x in cs]) for cs in combos]
        ok = np.array([[not {x[:2], x[2:]} & {y[:2], y[2:]} for y in combos[he]] for x in combos[me]], float)
        win = np.sign(power[me][:, None] - power[he][None, :]) / 2 + 0.5
        order = np.argsort(power[he], kind="stable")
        w = [np.array([h["weight"] * h["reach"] for h in root["players"][p]["hands"]]) for p in (0, 1)]

        def ev(path, rm, rv, hero_bets) -> float:
            n = self.c.node(list(path))
            if n["node_type"] != "action":
                paid = n["put"][me] - root["put"][me]
                if n["node_type"] == "terminal_fold":
                    won = float(folder[0] == he)
                    return (won * n["pot"] - paid) * float(rm @ ok @ rv)
                return float(rm @ (ok * (win * n["pot"] - paid)) @ rv)
            kinds = [a["kind"] for a in n["actions"]]
            strat = np.array([h["strategy"] for h in n["players"][n["player"]]["hands"]], float)
            if n["player"] == he and folds and hero_bets == 1 and n["put"][me] > n["put"][he]:
                f = folds(self.faced(path))
                mass = np.cumsum(rv[order]) / max(rv.sum(), 1e-12)
                strat = np.zeros_like(strat)
                raise_i = next((i for i, k in enumerate(kinds) if k in ("bet", "raise")), 1)
                strat[order, np.where(mass <= f, 0, np.where(mass > 1 - RAISE, raise_i, 1))] = 1
            total = 0.0
            for i, k in enumerate(kinds):
                folder[0] = n["player"] if k == "fold" else folder[0]
                m, v = (rm * strat[:, i], rv) if n["player"] == me else (rm, rv * strat[:, i])
                bet = n["player"] == me and k in ("bet", "raise")
                total += ev(path + (("action", i),), m, v, hero_bets + bet)
            return total

        folder = [0]
        return ev((), w[me], w[he], 0) / float(w[me] @ ok @ w[he]) / self.pot * 100

    def read(self, sizes, f75: float) -> dict[str, tuple[float, float]]:
        """belief -> (EV under that belief, EV against the true villain)."""
        out = {}
        for belief, slope in BELIEFS.items():
            self.solve(sizes)
            villain = villain_nodes(self.c, 1 - self.hero, preflop_aggressor=1)
            self.lock(villain, f75, slope)
            self.c._call("POST", "/api/trust", {"trust": TRUST})
            self.c.solve(2000, 0.05)
            truth = self.score(lambda s: fold_share(f75, s, TRUE_SLOPE))
            believed = self.score(lambda s, k=slope: fold_share(f75, s, k))
            out[belief] = (believed, truth)
        return out


def spot(args) -> dict | None:
    seed, spr, reads = args
    board = random.Random(seed).sample(DECK, 5)
    with GTOpenServer(threads=1) as c:
        ts = StreetSolve.solve(c, board[:4], OOP, IP, 10.0, 10.0 * spr, TURN_RIVER_TREE, 200)
        path = (("action", 0), ("action", 1), ("action", 1))  # check, bet 2/3 pot, call
        put = ts.node(path)["put"][0] - ts.root_put[0]
        ranges = ts.ranges_after(path + (("card", board[4]),), board)
        if ranges is None:
            return None
        pot, stack = 10.0 + 2 * put, 10.0 * spr - put
        out = {"board": "".join(board), "pot": pot, "stack": stack}
        for hero, name in ((0, "oop"), (1, "ip")):
            r = River(c, board, ranges, pot, stack, hero)
            out[name] = {
                "gto": {s: r.gto([s]) for s in GRID},
                "dense": r.gto(GRID),
                "read": {f: {s: r.read([s], f) for s in GRID} for f in FOLDS} if reads else {},
            }
    return out


def report(rows: list[dict]) -> None:
    mean = lambda xs: float(np.mean(list(xs)))  # noqa: E731
    live = LIVE[0]
    for name in ("oop", "ip"):
        rs = [r[name] for r in rows]
        print(f"\n{name}: {len(rs)} rivers, hero EV minus the live menu's (75% + all-in), % of pot")
        gain = [max(r["gto"].values()) - r["gto"][live] for r in rs]
        print(
            f"  GTO best single size {mean(gain):+.2f} (max {max(gain):+.2f}), dense menu "
            f"{mean(r['dense'] - r['gto'][live] for r in rs):+.2f}"
        )
        for f in rs[0]["read"]:
            print(f"  villain folds {f:.0%} to a 75% bet:")
            for belief in BELIEFS:
                pick = [max(GRID, key=lambda s, r=r: r["read"][f][s][belief][0]) for r in rs]
                ref = [r["read"][f][live]["flat"][1] for r in rs]  # live today: 75% + all-in, flat read
                won = [r["read"][f][s][belief] for r, s in zip(rs, pick, strict=True)]
                print(
                    f"    {belief:5} read: believes {mean(w[0] for w in won) - mean(r['read'][f][live][belief][0] for r in rs):+.1f}, "
                    f"really {mean(w[1] for w in won) - mean(ref):+.1f}   sizes {sorted(pick)}"
                )
            print(
                f"    curve read, live menu: really "
                f"{mean(r['read'][f][live]['curve'][1] for r in rs) - mean(r['read'][f][live]['flat'][1] for r in rs):+.1f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, default=12)
    ap.add_argument("--spr", type=float, default=9.0, help="stack / pot on the turn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gto-only", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for r in ex.map(spot, [(a.seed + i, a.spr, not a.gto_only) for i in range(a.boards)]) if r]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    report(rows)


if __name__ == "__main__":
    main()

"""Phase 5 probe: style-specific "offset GTO" on a few flops, with the trust (RNR) dial.

For each bot style: estimate its postflop action mix per (street, preflop role, situation)
from public hand histories of the bot playing the simulated population; lock those reads
onto every villain decision of a solved flop spot (GTOpen per-node fit locks, labelled as
profile reads); re-solve only the hero at each trust level. Report per flop, style, trust:

* hero EV against the read (what the offset strategy wins if the read is right);
* hero EV when the villain best-responds instead (what it loses if the read is wrong);
* the same two numbers for the plain GTO strategy, and the time per step.

Mechanics and cost only: the reads are bot averages over all boards, so the EV numbers are
not a win rate. The match against the bots on fresh deals is the real test.

  python scripts/probe_offset_gto.py --styles maniac,station,nit --flops Kh7d2c,9h8h6c,AsQd4c --out probe.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.agents.rule_based import ARCHETYPES
from apai.features.roles import RoleCounts
from apai.modeling.population import BASES, play_stream
from apai.modeling.role_profile import estimate
from apai.solvers.gtopen import GTOpenServer, PostflopSpot, PreflopGame
from apai.solvers.locking import apply_locks, villain_nodes
from apai.solvers.postflop import FLOP_TREE
from apai.solvers.preflop import PreflopSolution

BIG_BLIND = 2
MIN_CHANCES = 20


def bot_reads(style: str, hands: int, seed: int, workers: int) -> dict[tuple[str, str, str], RoleCounts]:
    """Counts per (street, role, situation) of ``style`` from its public decisions."""
    pop = [
        {"id": i, "base": b, "style": dataclasses.asdict(ARCHETYPES[b + "_v2"])} for i, b in enumerate(BASES)
    ]
    me = BASES.index(style)
    chunks = [(me, pop, hands // workers, seed + k) for k in range(workers)]
    with Pool(workers) as p:
        res = p.map(play_stream, chunks)
    cells: dict[tuple, RoleCounts] = defaultdict(RoleCounts)
    for r in res:
        for hand in r["role_decisions"]:
            for ctx, lab in hand:
                street, _, rs, _, _ = ctx
                if street == "preflop":
                    continue
                role, sit = rs.split("/")
                for key in (
                    (street, role, sit),
                    ("postflop", role, "facing_bet" if sit.startswith("facing") else sit),
                ):
                    cells[key].counts[lab] += 1
    return dict(cells)


def make_targets(cells, strength: float = 5.0):
    def targets(street: str, role: str, sit: str):
        for key in (
            (street, role, sit),
            ("postflop", role, "facing_bet" if sit.startswith("facing") else sit),
        ):
            c = cells.get(key)
            if c is not None and c.n >= MIN_CHANCES:
                return np.array(estimate(c, sit, strength=strength).probs)
        return None  # no read: the villain stays frozen at the solved strategy

    return targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--styles", default="maniac,station,nit")
    ap.add_argument("--flops", default="Kh7d2c,9h8h6c,AsQd4c")
    ap.add_argument("--line", default="2-1", help="preflop line of the spot, as in build_flop_library")
    ap.add_argument(
        "--aggressor",
        choices=["ip", "oop", "none"],
        default="ip",
        help="last preflop raiser of --line: 2-1 the button (ip), 2-2-1 the big blind (oop), 1-0 none",
    )
    ap.add_argument("--stack", type=float, default=100.0)
    ap.add_argument("--trust", default="1,0.8,0.5,0.3")
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--sim-hands", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max-cards", type=int, default=None, help="lock only this many runouts per chance node")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    reads = {}
    for s in args.styles.split(","):
        t = time.monotonic()
        reads[s] = bot_reads(s, args.sim_hands, 9_000, args.workers)
        print(f"read {s}: {time.monotonic() - t:.0f}s", flush=True)
    trusts = [float(x) for x in args.trust.split(",")]
    report = {"settings": {k: str(v) for k, v in vars(args).items()}, "runs": []}

    def ev(c, exploiter):
        v = c._call("POST", "/api/exploit", {"path": [], "exploiter": exploiter})
        return v["avg_cur_ev"], v["avg_br_ev"]

    with GTOpenServer(threads=args.threads) as c:
        c.timeout = 3600
        pf = PreflopSolution.solve(c, PreflopGame.heads_up(args.stack))
        ex = pf.node(tuple(int(x) for x in args.line.split("-"))).export
        pot, eff = ex["pot_bb"] * BIG_BLIND, ex["eff_stack_bb"] * BIG_BLIND
        aggressor = {"ip": 1, "oop": 0, "none": None}[args.aggressor]

        def fresh(flop):
            c.build_spot(
                PostflopSpot(
                    flop,
                    ex["range_oop"],
                    ex["range_ip"],
                    pot,
                    eff,
                    oop=FLOP_TREE.sizes,
                    ip=FLOP_TREE.sizes,
                    max_raises=FLOP_TREE.max_raises,
                    add_allin=FLOP_TREE.add_allin,
                    allin_threshold_pct=FLOP_TREE.allin_threshold_pct,
                )
            )
            c._call("POST", "/api/trust", {"trust": None})
            t = time.monotonic()
            c.solve(max_iterations=args.iterations, target_exploit_pct=args.target)
            return time.monotonic() - t

        for flop in args.flops.split(","):
            for villain in (0, 1):
                hero = 1 - villain
                # the tree is the same for every read and trust: walk it once per spot
                solve_s = fresh(flop)
                gto_vs_gto = ev(c, hero)[0]
                t = time.monotonic()
                nodes = villain_nodes(c, villain, aggressor, max_cards=args.max_cards)
                walk_s = time.monotonic() - t
                print(f"{flop} villain {villain}: {len(nodes)} nodes walked in {walk_s:.0f}s", flush=True)
                for style in reads:
                    targets = make_targets(reads[style])
                    for k, trust in enumerate(trusts):
                        if k or style != next(iter(reads)):
                            solve_s = fresh(flop)
                        t = time.monotonic()
                        rep = apply_locks(c, nodes, targets, check=10 if k == 0 else 0)
                        lock_s = time.monotonic() - t
                        gto_vs_read = ev(c, hero)[0]
                        c._call("POST", "/api/trust", {"trust": None if trust >= 1 else trust})
                        t = time.monotonic()
                        c.solve(max_iterations=args.iterations, target_exploit_pct=args.target)
                        resolve_s = time.monotonic() - t
                        hero_vs_read = ev(c, hero)[0]
                        c._call("POST", "/api/locks/clear", None)
                        vbr = c._call("POST", "/api/exploit", {"path": [], "exploiter": villain})
                        run = {
                            "flop": flop,
                            "villain": villain,
                            "style": style,
                            "trust": trust,
                            "pot": pot,
                            "gto_vs_gto": gto_vs_gto,
                            "gto_vs_read": gto_vs_read,
                            "offset_vs_read": hero_vs_read,
                            "offset_vs_best_response": pot - vbr["avg_br_ev"],
                            "locked": rep.locked,
                            "frozen": rep.frozen,
                            "cells": {"/".join(k): v for k, v in rep.cells.items()},
                            "seconds": {
                                "solve": round(solve_s, 1),
                                "walk": round(walk_s, 1),
                                "lock": round(lock_s, 1),
                                "resolve": round(resolve_s, 1),
                            },
                        }
                        report["runs"].append(run)
                        print(
                            json.dumps(
                                {
                                    k: (round(v, 2) if isinstance(v, float) else v)
                                    for k, v in run.items()
                                    if k != "cells"
                                }
                            ),
                            flush=True,
                        )
                        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

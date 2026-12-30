"""Cross-check GTOpen's river solves against Noam Brown's poker_solver.

Makes river spots the way the agent meets them: solve heads-up preflop, take a flop and
turn at random, solve the turn, follow the two strategies to the river and hand GTOpen
the ranges that got there. GTOpen solves each river with the agent's settings; then
poker_solver solves the same tree twice, with DCFR (GTOpen's own algorithm) and with
CFR+ (a different one), and ``river_check`` measures every answer. (The flop action is
skipped, so ranges are somewhat wider than in a real hand.)

Usage:
  python scripts/cross_check_poker_solver.py --spots 24 --stacks 100,200,500
Needs gto-server (GTOPEN_BIN or GTOPEN_DIR) and poker_solver (POKER_SOLVER_BIN).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import statistics
import time
from pathlib import Path

from apai.solvers.gtopen import GTOpenServer, PreflopGame
from apai.solvers.postflop import TREES, StreetSolve
from apai.solvers.preflop import PreflopSolution
from apai.solvers.ranges import RANKS, SUITS
from apai.solvers.river_check import PokerSolver, check_river

LINES = {"limp": (1, 0), "raise": (2, 1), "3bet": (2, 2, 1)}  # preflop action indices
RIVER_ITERATIONS, RIVER_TARGET = 300, 0.5  # HeadsUpGtoAgent's defaults


def river_spot(client, preflop: PreflopSolution, line: str, shape, rng: random.Random, turn_iters: int):
    """(board, OOP range, IP range, pot, stack) on the river, or None if the hand ended earlier."""
    export = preflop.nodes[LINES[line]].export
    board = rng.sample([r + s for r in RANKS for s in SUITS], 5)
    pot, stack = 2 * export["pot_bb"], 2 * export["eff_stack_bb"]  # blinds 1/2
    turn = StreetSolve.solve(
        client, board[:4], export["range_oop"], export["range_ip"], pot, stack, shape, turn_iters, 1.0
    )
    path = ()
    while (node := turn.node(path))["node_type"] == "action":
        # a random action, weighted by how often the acting range takes it
        hands = [h for h in node["players"][node["player"]]["hands"] if h.get("strategy")]
        freq = [sum(h["reach"] * h["strategy"][a] for h in hands) for a in range(len(node["actions"]))]
        freq = [0.0 if a["kind"] == "fold" else f for a, f in zip(node["actions"], freq, strict=True)]
        path = (*path, ("action", rng.choices(range(len(freq)), freq)[0]))
    if node["node_type"] != "chance":
        return None
    spent = node["put"][0] - pot / 2
    if stack - spent < 1:
        return None
    ranges = turn.ranges_after((*path, ("card", board[4])), board)
    return ranges and (board, *ranges, pot + 2 * spent, stack - spent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spots", type=int, default=24)
    ap.add_argument("--stacks", default="100,200,500", help="starting stacks in big blinds")
    ap.add_argument("--trees", default="default", help=f"bet-size trees, of {','.join(TREES)}")
    ap.add_argument("--reference-target", type=float, default=0.05, help="percent of pot, for CFR+")
    ap.add_argument("--turn-iters", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    stacks, trees = [int(s) for s in args.stacks.split(",")], args.trees.split(",")
    dcfr, cfr_plus = PokerSolver(algo="dcfr"), PokerSolver(algo="cfr+")
    rows = []
    with GTOpenServer(threads=args.threads) as client:
        games = {s: PreflopSolution.solve(client, PreflopGame.heads_up(s)) for s in stacks}
        k = 0
        while len(rows) < args.spots:
            stack, tree = stacks[k % len(stacks)], trees[k // len(stacks) % len(trees)]
            line = list(LINES)[rng.randrange(len(LINES))]
            k += 1
            shape = TREES[tree][1]
            spot = river_spot(client, games[stack], line, shape, rng, args.turn_iters)
            if spot is None:
                continue
            t = time.monotonic()
            solve = StreetSolve.solve(client, *spot, shape, RIVER_ITERATIONS, RIVER_TARGET)
            wall = time.monotonic() - t
            same = check_river(solve, dcfr, RIVER_TARGET)
            ref = check_river(solve, cfr_plus, args.reference_target)
            pot = spot[3]
            row = {
                "board": " ".join(spot[0]),
                "stack_bb": stack,
                "line": line,
                "tree": tree,
                "pot": round(pot, 1),
                "behind": round(spot[4], 1),
                "nodes": solve.status["tree"]["nodes"],
                "hands": [solve.status["tree"]["hands_oop"], solve.status["tree"]["hands_ip"]],
                "gtopen": {
                    "claimed_pct": solve.status["exploit_pct"],
                    "measured_pct": same.gtopen.exploit_pct,
                    "iterations": solve.status["iteration"],
                    "solve_ms": 1000 * solve.status["elapsed_secs"],
                    "wall_ms": 1000 * wall,
                },
            }
            for name, c in (("dcfr", same), ("cfr+", ref)):
                row[name] = {
                    "claimed_pct": c.other_claimed_pct,
                    "measured_pct": c.other.exploit_pct,
                    "iterations": c.other_result.iterations,
                    "solve_ms": 1000 * c.other_result.solve_seconds,
                    "wall_ms": 1000 * c.other_result.wall_seconds,
                    "value_diff_pct": 100 * (c.gtopen.value - c.other.value) / pot,
                    "max_root_freq_diff": max(abs(x - y) for x, y in c.root_freq.values()),
                    "root_freq": c.root_freq,
                    "problems": c.problems(),
                }
            rows.append(row)
            print(
                f"{len(rows):3d} {row['board']} {stack}bb {line:5s} {tree} nodes={row['nodes']} "
                f"gtopen {row['gtopen']['claimed_pct']:.3f}/{row['gtopen']['measured_pct']:.3f}% "
                f"{row['gtopen']['solve_ms']:.0f}ms | dcfr {row['dcfr']['measured_pct']:.3f}% "
                f"{row['dcfr']['solve_ms']:.0f}ms dfreq={row['dcfr']['max_root_freq_diff']:.4f} | "
                f"cfr+ {row['cfr+']['measured_pct']:.3f}% dfreq={row['cfr+']['max_root_freq_diff']:.3f} "
                f"dvalue={row['cfr+']['value_diff_pct']:+.3f}% "
                f"{row['dcfr']['problems'] + row['cfr+']['problems'] or 'ok'}",
                flush=True,
            )

    def col(solver: str, key: str) -> list[float]:
        return [r[solver][key] for r in rows]

    gap = [abs(r["gtopen"]["claimed_pct"] - r["gtopen"]["measured_pct"]) for r in rows]
    summary = {
        "spots": len(rows),
        "spots_with_problems": sum(bool(r["dcfr"]["problems"] or r["cfr+"]["problems"]) for r in rows),
        "gtopen_claimed_vs_measured_max_pct": max(gap),
        "gtopen_measured_pct_max": max(col("gtopen", "measured_pct")),
        "value_diff_pct_max": max(abs(x) for x in col("cfr+", "value_diff_pct")),
        "root_freq_diff_dcfr_max": max(col("dcfr", "max_root_freq_diff")),
        "root_freq_diff_cfr+_median": statistics.median(col("cfr+", "max_root_freq_diff")),
        "root_freq_diff_cfr+_max": max(col("cfr+", "max_root_freq_diff")),
        "solve_ms_median": {s: statistics.median(col(s, "solve_ms")) for s in ("gtopen", "dcfr")},
        "wall_ms_median": {s: statistics.median(col(s, "wall_ms")) for s in ("gtopen", "dcfr")},
        "ms_per_iteration_median": {
            s: statistics.median(r[s]["solve_ms"] / r[s]["iterations"] for r in rows)
            for s in ("gtopen", "dcfr")
        },
    }
    print(json.dumps(summary, indent=2))
    out = args.out or Path("experiments") / f"{dt.date.today():%Y%m%d}-poker-solver-check" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    out.write_text(
        json.dumps({"settings": settings, "summary": summary, "spots": rows}, indent=1), encoding="utf-8"
    )
    print("wrote", out)


if __name__ == "__main__":
    main()

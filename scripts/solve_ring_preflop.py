"""Solve a 3-9 player preflop game once and keep it as a GTOpen save.

  python scripts/solve_ring_preflop.py --players 6 --stack-bb 100 --name ring6-100bb

The save lands in <GTOpen>/saves/preflop/<name>.gtop; ring_vs_bots.py and the live server
load it by name instead of solving again. Prints the tree size first (--estimate-only
stops there) and, after the solve, each position's unopened raise/limp frequency as a
sanity check.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext

from apai.solvers.gtopen import GTOpenClient, GTOpenServer, PreflopGame
from apai.solvers.preflop import LazyPreflop
from apai.solvers.ranges import class_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=6)
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--open", default="2.5", help="open raise sizes in bb, comma separated")
    ap.add_argument("--raise-mult", default="3", help="re-raise multiples, comma separated")
    ap.add_argument("--max-raises", type=int, default=4)
    ap.add_argument("--no-limp", action="store_true")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--gap", type=float, default=0.01, help="target best-response gap (bb)")
    ap.add_argument("--name", default=None, help="save name (default ring<players>-<stack>bb)")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--gtopen-url", default=None)
    args = ap.parse_args()

    game = PreflopGame.ring(
        args.players,
        args.stack_bb,
        open_raises=[float(x) for x in args.open.split(",")],
        raise_mults=[float(x) for x in args.raise_mult.split(",")],
        max_raises=args.max_raises,
        limp=not args.no_limp,
    )
    name = args.name or f"ring{args.players}-{args.stack_bb:g}bb"
    server = (
        nullcontext(GTOpenClient(args.gtopen_url)) if args.gtopen_url else GTOpenServer(threads=args.threads)
    )
    with server as client:
        client.timeout = 6 * 3600
        est = client.preflop_estimate(game)
        print("estimate:", json.dumps(est), flush=True)
        if args.estimate_only:
            return
        if not est.get("ok", True):
            raise SystemExit("tree too large for the server limits; try --max-raises 3 or --no-limp")
        t = time.monotonic()
        pf = LazyPreflop.solve(client, game, iterations=args.iterations, target_gap=args.gap, save_as=name)
        print(f"solved in {time.monotonic() - t:.0f}s; saved as {name}", flush=True)
        print("status:", json.dumps(client.preflop_session().get("publication", {})), flush=True)
        # unopened frequencies: walk folds to each position in turn
        path: tuple[int, ...] = ()
        for _ in game.positions[:-1]:
            node = pf.node(path)
            if node is None or node.kind != "action":
                break
            combos = [
                6 if class_label(c)[0] == class_label(c)[1] else 4 if class_label(c).endswith("s") else 12
                for c in range(169)
            ]
            freq = {}
            for a, act in enumerate(node.actions):
                freq[act.label] = sum(node.strategy[a * 169 + c] * combos[c] for c in range(169)) / 1326
            print(
                f"{node.actor_pos:4s} unopened: " + ", ".join(f"{k} {v:.1%}" for k, v in freq.items()),
                flush=True,
            )
            fold = next((i for i, x in enumerate(node.actions) if x.kind == "fold"), None)
            if fold is None:
                break
            path += (fold,)


if __name__ == "__main__":
    main()

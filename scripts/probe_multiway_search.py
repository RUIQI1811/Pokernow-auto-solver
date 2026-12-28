"""Time the depth-limited multiway solve and check it against GTOpen's full 3-way solve.

  python scripts/probe_multiway_search.py --preflop ring6-100bb --boards 5 --streets flop,turn,river

A CO open called by the button and the big blind (3-player save: BTN open, both blinds call), on
random boards. The ranges on the turn and river are the preflop ones (no earlier action), so
the later streets are wider than in a real hand. Per spot: seconds of our solve, and for the turn and river
GTOpen's tree size, seconds, engine (gpu / cpu), iterations and best-response gap, then how
far apart the two strategies are (range-weighted share of the time they act differently, at
the first few decisions of the street). A full 3-way flop is only sized (--full-flop solves
it). Results: docs/phase9-multiway-search.md.
"""

from __future__ import annotations

import argparse
import random
import time
from contextlib import nullcontext
from statistics import fmean

from apai.agents.hand_strength import FULL_DECK, class_combos
from apai.solvers.gtopen import GTOpenClient, GTOpenError, GTOpenServer, StreetSizes
from apai.solvers.multiway import MultiShape, MultiwaySolve
from apai.solvers.preflop import LazyPreflop, translate

SHAPE = MultiShape()
# the same street menu, with one 3/4-pot bet on later streets
STREET = StreetSizes(list(SHAPE.bets), list(SHAPE.raises))
LATER = StreetSizes([75], [])
CHECKS = [(), (0,), (0, 0), (1,), (2,), (1, 1)]  # decisions compared, as action indices


def three_way_line(pf: LazyPreflop) -> tuple[list, float, float]:
    """Ranges in postflop order, pot and stack (bb) of open / call / call."""
    pos = pf.game.positions
    opener = "BTN" if len(pos) == 3 else "CO"
    callers = {"SB", "BB"} if len(pos) == 3 else {"BTN", "BB"}
    path: tuple[int, ...] = ()
    while (node := pf.node(path)) is not None and node.kind == "action":
        kind = "raise" if node.actor_pos == opener and len(callers) == 2 else "fold"
        if node.actor_pos in callers and kind == "fold" and opener not in callers:
            kind = "call"
            callers.discard(node.actor_pos)
        path += (translate(node, kind, pf.game.open_raises[0], False),)
        if not callers:
            node = pf.node(path)
            break
    if node is None or len(node.live) != 3:
        raise SystemExit("the preflop save does not have the open / call / call line")
    order = sorted(node.live, key=lambda p: (pos.index(p) - (len(pos) - 2)) % len(pos))
    size = pf.game.open_raises[0]
    dead = sum(b for p, b in zip(pos, pf.game.posts, strict=True) if p not in node.live)
    return [class_combos(node.reaches[p]) for p in order], 3 * size + dead, pf.game.stack_bb - size


def compare(ours: MultiwaySolve, client: GTOpenClient) -> float:
    gaps = []
    for path in CHECKS:
        node, ref = ours.node(path), client.mw_node(list(path))
        if node.kind != "action" or len(node.actions) != len(ref["actions"]):
            continue
        num = den = 0.0
        for h in ref["hands"]:
            mine = ours.strategy(path, (h["combo"][:2], h["combo"][2:]))
            if mine is not None and h["weight"] > 0:
                num += h["weight"] * sum(abs(a - b) for a, b in zip(mine, h["strategy"], strict=True)) / 2
                den += h["weight"]
        if den:
            gaps.append(num / den)
    return fmean(gaps) if gaps else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflop", default="ring6-100bb")
    ap.add_argument("--boards", type=int, default=5)
    ap.add_argument("--streets", default="flop,turn,river")
    ap.add_argument("--iters", type=int, default=200, help="our iterations")
    ap.add_argument("--ref-iters", type=int, default=100, help="GTOpen iterations at most")
    ap.add_argument("--ref-gap", type=float, default=0.5, help="GTOpen target gap, %% of the pot")
    ap.add_argument("--no-ref", action="store_true", help="only time our solve")
    ap.add_argument("--full-flop", action="store_true", help="solve the full 3-way flop too (slow)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--gtopen-url", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    server = (
        nullcontext(GTOpenClient(args.gtopen_url)) if args.gtopen_url else GTOpenServer(threads=args.threads)
    )
    with server as client:
        client.timeout = 3600
        ranges, pot, stack = three_way_line(LazyPreflop.load(client, args.preflop))
        texts = [",".join(f"{c}:{w:.4g}" for c, w in r if w > 1e-3) for r in ranges]
        for street in args.streets.split(","):
            cards = {"flop": 3, "turn": 4, "river": 5}[street]
            for _ in range(args.boards):
                board = rng.sample(FULL_DECK, cards)
                t = time.monotonic()
                ours = MultiwaySolve(board, ranges, pot, stack, SHAPE, iterations=args.iters)
                line = f"{street:5s} {''.join(board):10s} ours {time.monotonic() - t:5.1f}s"
                line += f" hands {'/'.join(str(len(w)) for w in ours.weights)}"
                if not args.no_ref:
                    sizes = [STREET if s == cards - 3 else LATER for s in range(3)]
                    try:
                        info = client.mw_build("".join(board), texts, pot, [stack] * 3, sizes)
                        line += f" | full tree {info['nodes']:,} nodes {info['arena_mb_compressed']:,.0f} MB"
                        if street != "flop" or args.full_flop:
                            st = client.mw_solve(args.ref_iters, args.ref_gap)
                            line += (
                                f" {st['engine']} {st['elapsed']:.1f}s {st['iteration']} it"
                                f" gap {st['exploit_pct']:.2f}% | differ {compare(ours, client):.0%}"
                            )
                    except GTOpenError as e:
                        line += f" | full tree: {str(e)[:160]}"
                print(line, flush=True)


if __name__ == "__main__":
    main()

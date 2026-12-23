"""Flop solves with the turn value network against GTOpen's full solves (docs/phase10-value-net.md).

For each test flop (none of them in the training data), 100bb heads-up, FLOP_TREE:

1. GTOpen solves flop, turn and river: the reference;
2. each candidate gives a flop strategy: the network, the hand checked down after the flop
   (what is left without a network), and GTOpen itself with few iterations;
3. a candidate's flop strategy is locked for one player at a time and GTOpen re-solves the
   rest. What that player then loses against the reference, in percent of the pot, is what his
   flop strategy costs against a perfect opponent (his own turn and river play stay perfect).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from value_net import HAND_ID, TEST_FLOPS

from apai.solvers.gtopen import GTOpenServer, StreetSizes
from apai.solvers.postflop import FLOP_TREE, StreetSolve, TreeShape
from apai.solvers.value_net import COMBOS, COMPAT, SUITS, FlopBoard, FlopNetSolve, N, format_range, load_net

# FLOP_TREE as the network learned it. GTOpen lets the out-of-position player lead into the last
# street's bettor only at sizes listed as "donk"; FLOP_TREE has none. A turn solved on its own (the
# training data, and what live does on every turn) knows no earlier bettor, so there he may lead.
_FLOP, _TURN, _RIVER = FLOP_TREE.sizes
CHECK_TREE = TreeShape(
    sizes=[_FLOP, StreetSizes(_TURN.bet, _TURN.raise_, donk=_TURN.bet), _RIVER],
    max_raises=FLOP_TREE.max_raises,
    add_allin=FLOP_TREE.add_allin,
)

Strategy = dict[tuple[int, ...], dict[str, list[float]]]  # path -> combo -> action shares


def steps(path: tuple[int, ...]) -> tuple:
    return tuple(("action", a) for a in path)


def values(node: dict) -> list[float]:
    """Each player's average value at the root, in chips."""
    w, ev = np.zeros((2, N)), np.zeros((2, N))
    for p in (0, 1):
        for h in node["players"][p]["hands"]:
            i = HAND_ID[h["combo"]]
            w[p, i], ev[p, i] = h["weight"], h["ev"]
    mass = w * (w[::-1] @ COMPAT)
    return [float((mass[p] * ev[p]).sum() / mass[p].sum()) for p in (0, 1)]


def flop_strategy(solve: StreetSolve, paths) -> Strategy:
    out = {}
    for path in paths:
        node = solve.node(steps(path))
        out[path] = {h["combo"]: h["strategy"] for h in node["players"][node["player"]]["hands"]}
    return out


def symmetric(strategy: Strategy, flop: list[str]) -> Strategy:
    """The same play for hands that differ only by a renaming of suits this flop cannot tell apart
    (GTOpen solves such hands as one and refuses a lock that splits them, even by rounding)."""
    same = [
        p for p in itertools.permutations(SUITS) if {c[0] + p[SUITS.index(c[1])] for c in flop} == set(flop)
    ]
    out = {}
    for path, hands in strategy.items():
        ids = {HAND_ID[c]: np.array(f) for c, f in hands.items()}
        out[path] = {}
        for i in ids:
            c = COMBOS[i]
            twins = {HAND_ID["".join(x if x not in SUITS else p[SUITS.index(x)] for x in c)] for p in same}
            out[path][c] = [float(x) for x in np.mean([ids[t] for t in sorted(twins)], axis=0).round(6)]
    return out


def compare(ref: StreetSolve, paths, other: Strategy) -> dict:
    """Per decision: overall action shares of both, and the share of hands' play that differs,
    weighted by how often the hand gets there in the reference."""
    out = {}
    for path in paths:
        node = ref.node(steps(path))
        hands = [h for h in node["players"][node["player"]]["hands"] if h["reach"] > 0]
        w = np.array([h["reach"] * h["valid"] for h in hands])
        a = np.array([h["strategy"] for h in hands])
        mine = {HAND_ID[c]: s for c, s in other[path].items()}
        b = np.array([mine[HAND_ID[h["combo"]]] for h in hands])
        w = w / w.sum()
        out["".join(map(str, path)) or "root"] = {
            "actions": [x["kind"] for x in node["actions"]],
            "full": [round(float(x), 3) for x in w @ a],
            "candidate": [round(float(x), 3) for x in w @ b],
            "differs": round(float(w @ np.abs(a - b).sum(1) / 2), 3),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", action="append", default=[], help="NAME=FILE, repeatable")
    ap.add_argument("--preflop", required=True, help="preflop.pkl written by value_net.py gen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flops", default=",".join(TEST_FLOPS))
    ap.add_argument("--line", default="2,1")
    ap.add_argument("--iterations", type=int, default=120, help="reference solve")
    ap.add_argument("--resolve", type=int, default=120, help="iterations with each lock")
    ap.add_argument("--cost", default="", help="only these candidates get locked solves (default: all)")
    ap.add_argument(
        "--target", type=float, default=0.15, help="stop these two at this exploitability, %% pot"
    )
    ap.add_argument("--net-iterations", type=int, default=100)
    ap.add_argument("--few", type=int, default=50, help="GTOpen with few iterations, as a candidate; 0: off")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    line = pickle.loads(Path(args.preflop).read_bytes())[tuple(int(x) for x in args.line.split(","))]
    pot, stack = line["pot"], line["stack"]
    sizes = FLOP_TREE.sizes[0]
    nets = {"checked down": None} | {k: load_net(f) for k, f in (x.split("=", 1) for x in args.net)}
    results = []
    for flop in args.flops.split(","):
        cards = [flop[i : i + 2] for i in (0, 2, 4)]
        t = time.time()
        board = FlopBoard(cards)
        row: dict = {"flop": flop, "line": args.line, "setup_s": round(time.time() - t, 2), "candidates": {}}
        found: dict[str, Strategy] = {}
        seconds = {}
        for name, net in nets.items():
            t = time.time()
            s = FlopNetSolve(board, line["ranges"], pot, stack, net, sizes.bet, sizes.raise_)
            s.run(args.net_iterations)
            seconds[name] = time.time() - t
            found[name] = {p: s.strategy(i) for p, i in s.paths().items()}
            paths = list(s.paths())
            acts = {p: (s.nodes[i].player, len(s.nodes[i].actions)) for p, i in s.paths().items()}
        with GTOpenServer(threads=args.threads) as client:
            client.timeout = 7200
            text = [format_range(r) for r in line["ranges"]]
            t = time.time()
            few = args.few or args.iterations
            ref = StreetSolve.solve(client, cards, *text, pot, stack, CHECK_TREE, few, 0.01)
            for p, (who, n) in acts.items():
                node = ref.node(steps(p))
                assert (node["player"], len(node["actions"])) == (who, n), "the two trees differ"
            if args.few:
                seconds[f"full, {few} it"] = time.time() - t
                found[f"full, {few} it"] = flop_strategy(ref, paths)
                client.solve(max_iterations=args.iterations - few, target_exploit_pct=args.target)
                ref._cache.clear()
            row["full_s"], row["exploit_pct"] = round(time.time() - t, 1), client.status()["exploit_pct"]
            base = values(ref.node(()))
            row["value"] = [round(v, 4) for v in base]
            found = {name: symmetric(strat, cards) for name, strat in found.items()}
            for name, strat in found.items():
                row["candidates"][name] = {
                    "seconds": round(seconds[name], 2),
                    "decisions": compare(ref, paths, strat),
                }
            for name, strat in found.items():
                if args.cost and name not in args.cost.split(","):
                    continue
                cost, left = [], []
                for p in (0, 1):
                    # from scratch: going on from the reference, its averages wash out too slowly
                    client.build_spot(ref.spot)
                    for path in paths:
                        if acts[path][0] != p:
                            continue
                        edits = [{"combo": c, "freqs": f} for c, f in strat[path].items()]
                        client._call(
                            "POST",
                            "/api/lock",
                            {
                                "path": [{"type": "action", "index": a} for a in path],
                                "mode": {"kind": "hands", "edits": edits},
                                "label": "check",
                            },
                        )
                    st = client.solve(max_iterations=args.resolve, target_exploit_pct=args.target)
                    now = values(client.node([]))
                    left.append(round(st["exploit_pct"], 3))
                    cost.append(round(100 * (base[p] - now[p]) / pot, 3))
                row["candidates"][name] |= {"cost_pct_pot": cost, "exploit_pct": left}
                print(
                    flop,
                    name,
                    "cost % pot (OOP, IP)",
                    cost,
                    "solved to %",
                    left,
                    flush=True,
                )
        results.append(row)
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

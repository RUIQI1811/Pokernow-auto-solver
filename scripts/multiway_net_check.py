"""How good are the flop strategies made with the three-player network?
(docs/phase10-value-net.md, "Three players")

A full three-way solve to compare with does not fit in memory here, but it is not needed. Given
a flop strategy for all three players, every way the flop can end, with every turn card, is a
game of its own with known ranges. Each is solved to the river (tools/multiway_cfr). That gives
the true value of every hand after the flop, and so what each player could gain by
playing the flop differently: his best flop play against the candidate's flop play, minus the
candidate's own, both with best play afterwards. In percent of the pot, 0 = an equilibrium flop.

Candidates: the network, the hand checked down after the flop, and, with --search, the
Pluribus-style search of docs/phase9-multiway-search.md (a file of that branch).
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from apai.solvers.multiway_cfr import MultiwayCfr, Shape
from apai.solvers.multiway_net import MultiFlopNetSolve, dealt, load_multi
from apai.solvers.value_net import CARDS, COMBO_INDEX, COMBOS, HAS, SUITS, FlopBoard, N, load_net

SHAPE = Shape()
FLOPS = ["Js8s4c", "8d8h4s", "AhKd5h", "Th6d4s"]  # in no training data, not used in any check before
SLIP = 0.002  # every hand takes every action at least this often, so every range exists


def suit_maps(flop: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Renamings of the suits that leave the flop as it is: (new place of cards, of combos)."""
    out = []
    for p in itertools.permutations(range(4)):
        name = lambda c, p=p: c[0] + SUITS[p[SUITS.index(c[1])]]  # noqa: E731
        if {name(c) for c in flop} == set(flop):
            cards = np.array([CARDS.index(name(c)) for c in CARDS])
            combos = np.array([COMBO_INDEX[frozenset((name(c[:2]), name(c[2:])))] for c in COMBOS])
            out.append((cards, combos))
    return out


def solve_end(job: dict) -> tuple[int, int, np.ndarray]:
    """Best-response value (chips, the flop's bets not counted) of every hand after one flop end and
    one turn card."""
    s = MultiwayCfr(job["board"], job["ranges"], job["pot"], job["stack"], SHAPE, keep=job["keep"],
                    live=job["live"])  # fmt: skip
    s.run(job["iterations"])
    return job["leaf"], job["turn"], s.values(True)


def _name(nodes, i: int) -> str:
    """The line that leads to a node: "check bet call" ..."""
    for j, n in enumerate(nodes):
        if i in n.children:
            return f"{_name(nodes, j)} {n.names[n.children.index(i)]}".strip()
    return ""


def judge(solve: MultiFlopNetSolve, strategy: dict[int, torch.Tensor], flop: list[str], pool, args) -> dict:
    """What each player could gain on the flop against ``strategy`` ([action, hand] per node)."""
    b = solve.b
    maps = suit_maps(flop)
    place = np.full(N, -1)
    place[b.live] = np.arange(len(b.live))
    twins = [torch.from_numpy(place[m[b.live]]) for _, m in maps]
    strategy = {i: torch.stack([s[:, t] for t in twins]).mean(0) for i, s in strategy.items()}
    clean = strategy
    strategy = {i: (1 - SLIP * len(s)) * s + SLIP for i, s in strategy.items()}
    leaves = [i for i, n in enumerate(solve.nodes) if n.kind == "leaf"]
    turns = {min(int(m[0][t]) for m in maps) for t in b.turns}
    keep = np.zeros(N, bool)
    keep[b.live] = (solve.range > 0).any(0).numpy()
    found: dict[tuple[int, int], np.ndarray] = {}

    def leaf_values(reach):
        jobs = []
        for i in leaves:
            n = solve.nodes[i]
            full = np.zeros((3, N), np.float32)
            full[:, b.live] = reach[i].numpy()
            for t in sorted(turns):
                w = full * (HAS[:, t] == 0)
                jobs.append(
                    {
                        "leaf": i, "turn": t, "board": [*b.cards, t], "keep": keep, "live": n.live,
                        "ranges": w / w.max(1, keepdims=True), "pot": solve.pot + sum(n.put),
                        "stack": solve.stack - max(n.put), "iterations": args.iterations,
                    }
                )  # fmt: skip
        jobs.sort(key=lambda j: -sum(j["live"]))
        for i, t, v in pool.map(solve_end, jobs, chunksize=1):
            for cards, combos in maps:  # the turns that are the same up to suits
                same = np.empty_like(v)
                same[:, combos] = v
                found[i, int(cards[t])] = same
        out = {}
        for i in leaves:
            n = solve.nodes[i]
            put = torch.tensor(n.put)[:, None]
            tot = torch.zeros_like(reach[i])
            for k, t in enumerate(b.turns):
                r = reach[i] * b.on_turn[k]
                mass = dealt(r, (r @ b.compat) * b.on_turn[k], solve.has)
                value = torch.from_numpy(np.nan_to_num(found[i, t][:, b.live]))
                tot += (value - put) * mass
            out[i] = tot * solve.p_turn
        return out

    solve.leaf_values = leaf_values
    reach, value = solve.sweep(lambda i: strategy[i])
    mass = solve._mass(solve.range) * solve.range
    total = mass.sum(1)
    gain, slipless, ev, where = [], [], [], {}
    for p in range(3):
        best = {}
        own = {0: solve.range[p]}  # his own chance to get to a node, without slips
        for i, n in enumerate(solve.nodes):
            for a, c in enumerate(n.children):
                own[c] = own[i] * clean[i][a] if n.player == p else own[i]
        lost = 0.0
        for i in reversed(range(len(solve.nodes))):
            n = solve.nodes[i]
            if n.kind != "action":
                best[i] = value[i][p]
            elif n.player == p:
                each = torch.stack([best[c] for c in n.children])
                best[i] = each.amax(0)
                miss = float(((best[i] - (clean[i] * each).sum(0)) * own[i]).sum() / total[p])
                where[_name(solve.nodes, i)] = round(miss / solve.pot * 100, 3)
                lost += miss
            else:
                best[i] = sum(best[c] for c in n.children)
        now = value[0][p]
        gain.append(float(((best[0] - now) * solve.range[p]).sum() / total[p]) / solve.pot * 100)
        slipless.append(lost / solve.pot * 100)
        ev.append(float((now * solve.range[p]).sum() / total[p]) / solve.pot * 100)
    root = strategy[0]
    w = solve.range[0] / solve.range[0].sum()
    return {
        "gain_pct_pot": [round(x, 3) for x in gain],
        "mean": round(float(np.mean(gain)), 3),
        # the same without what the forced slips (SLIP) of the player himself cost
        "mean_without_slips": round(float(np.mean(slipless)), 3),
        "worst_decisions": dict(sorted(where.items(), key=lambda x: -x[1])[:6]),
        "ev_pct_pot": [round(x, 2) for x in ev],
        "first_player_bets": round(float(root[1] @ w), 3),
    }


def by_search(path: str, flop, ranges, pot, stack, solve, iterations: int) -> dict[int, torch.Tensor]:
    """The flop strategy of phase 9's search on the same flop tree."""
    spec = importlib.util.spec_from_file_location("multiway_search", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["multiway_search"] = mod
    spec.loader.exec_module(mod)
    text = [[(COMBOS[i], float(r[i])) for i in np.flatnonzero(r > 0)] for r in ranges]
    shape = mod.MultiShape(bets=tuple(SHAPE.bets[0]), raises=tuple(SHAPE.raises[0]), allin_spr=0)
    s = mod.MultiwaySolve(flop, text, pot, stack, shape, iterations=iterations)
    out = {}
    where = {int(i): k for k, i in enumerate(solve.b.live)}

    def walk(i, path_) -> None:
        n, theirs = solve.nodes[i], s.node(path_)
        if n.kind != "action":
            return
        assert (n.player, n.names) == (theirs.player, [k for k, _ in theirs.actions]), "the trees differ"
        x = torch.full((len(n.names), len(solve.b.live)), 1 / len(n.names))
        play = s.node_strategy(path_)
        for c, k in s._index[n.player].items():
            x[:, where[COMBO_INDEX[c]]] = torch.from_numpy(np.asarray(play[:, k], np.float32))
        out[i] = x
        for a, c in enumerate(n.children):
            walk(c, (*path_, a))

    walk(0, ())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", action="append", default=[], help="NAME=FILE, repeatable")
    ap.add_argument("--pair-net", required=True, help="the heads-up network")
    ap.add_argument("--search", help="src/apai/solvers/multiway.py of the phase 9 branch")
    ap.add_argument("--checked-down", action="store_true")
    ap.add_argument("--lines", required=True)
    ap.add_argument("--line", default="3-handed SB/BB/BTN (2, 1, 1)")
    ap.add_argument("--flops", default=",".join(FLOPS))
    ap.add_argument("--net-iterations", type=int, default=100)
    ap.add_argument("--search-iterations", type=int, default=200)
    ap.add_argument("--iterations", type=int, default=30, help="for every turn game")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    line = next(x for x in pickle.loads(Path(args.lines).read_bytes()) if x["name"] == args.line)
    pot, stack = line["pot"], line["stack"]
    ranges = np.where(line["ranges"] > 0.01, line["ranges"], 0).astype(np.float32)
    pair = load_net(args.pair_net)
    results = []
    with ProcessPoolExecutor(args.threads) as pool:
        for text in args.flops.split(","):
            flop = [text[i : i + 2] for i in (0, 2, 4)]
            t = time.time()
            board = FlopBoard(flop)
            setup = time.time() - t
            jobs = {name: load_multi(f) for name, f in (x.split("=", 1) for x in args.net)}
            if args.checked_down:
                jobs["checked down"] = None
            if args.search:
                jobs["search"] = None
            for name, net in jobs.items():
                t = time.time()
                s = MultiFlopNetSolve(board, ranges, pot, stack, net, pair if net else None, SHAPE)
                if name == "search":
                    play = by_search(args.search, flop, ranges, pot, stack, s, args.search_iterations)
                else:
                    s.run(args.net_iterations)
                    play = {i: s.average(i) for i in s.regret}
                took = time.time() - t
                t = time.time()
                row = {"flop": text, "candidate": name, "setup_s": round(setup, 2), "seconds": round(took, 2)}
                row |= judge(s, play, flop, pool, args) | {"check_s": round(time.time() - t)}
                results.append(row)
                print(json.dumps(row), flush=True)
                Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

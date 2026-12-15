"""Robustness of the offset strategy to read errors (EasyGTO node-locking part 2, "use a range
of frequencies"): shift every read cell by +/- ``--shift`` (10 points) and measure how much our
own strategy moves, next to how much the read itself moved it away from GTO.

For each bot: a read from ``--hands`` hands of the bot against a rule-based stand-in for us
(the TAG bot), the same cells as the live tracker. Then, on a few turn spots of a raised pot
(GTO preflop ranges, both seats: the bot as preflop caller and as preflop raiser), four solves
at each trust level: plain GTO, locked to the read, and locked to the read shifted up and down.
A shift moves ``fold`` where the bot faces a bet (the rest from / to passive) and ``aggressive``
where he can bet (against passive).

Measures, for our decisions (turn and river, ``--max-cards`` river cards):

* ``move``: mean |change| of our action frequencies per node (reach-weighted), in points;
* ``flip``: share of our combos (reach-weighted) whose most-played action changes at our first
  decision.

``exploit`` = GTO -> read; ``+shift`` / ``-shift`` = read -> shifted read. Robust when the
shifted moves are small next to the exploit and point the same way.

    python scripts/read_robustness.py [--out out.json]   (needs GTOPEN_DIR or GTOPEN_URL)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from apai.agents import make_agent
from apai.agents.offset_gto import ReadTracker
from apai.env import TableConfig
from apai.eval.arena import run_match
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.solvers.gtopen import GTOpenClient, GTOpenServer, PreflopGame
from apai.solvers.locking import _steps, apply_locks, node_freqs, spread, villain_nodes
from apai.solvers.postflop import TURN_RIVER_TREE, StreetSolve
from apai.solvers.preflop import PreflopSolution

BOARDS = [["Ks", "8d", "4c", "2h"], ["Jh", "Th", "6c", "3s"], ["Qd", "7s", "7c", "Ah"]]


def bot_read(name: str, hands: int, seed: int, reads: str | None = None):
    """The bot's read: from a finished match's checkpoint (``<reads><name>.partial.json``, the
    offset agent's own tracker) when given, else from ``hands`` hands against the TAG bot."""
    if reads:
        with open(f"{reads}{name}.partial.json", encoding="utf-8") as f:
            state = json.load(f)["tracker"]
        tr = ReadTracker(name)
        tr.restore(state)
        return tr
    tr = ReadTracker(name, refresh=10**9)
    hero = make_agent("tag", name="hero", seed=seed)
    bot = make_agent(name, name=name, seed=seed + 1)
    run_match(
        [hero, bot], TableConfig(n_players=2, starting_stack=200), hands // 2, seed=seed, on_hand=tr.observe
    )
    tr._cells = {k: type(v)(list(v.counts)) for k, v in tr._pending.items()}
    tr.read_hands = tr.hands
    return tr


def shifted(targets, d: float):
    def f(street, role, sit):
        t = targets(street, role, sit)
        if t is None:
            return None
        t = np.array(t, float)
        main = FOLD if sit.startswith("facing") else AGGRESSIVE
        new = t.copy()
        new[main] = np.clip(t[main] + d, 0, 1)
        moved = new[main] - t[main]
        # passive absorbs the change; anything left comes from the third group
        new[PASSIVE] -= moved
        if new[PASSIVE] < 0:
            other = AGGRESSIVE if main == FOLD else FOLD
            new[other] += new[PASSIVE]
            new[PASSIVE] = 0
        new = np.clip(new, 0, None)
        return new / new.sum()

    return f


def hero_view(client: GTOpenClient, hero: int, max_cards: int):
    """Our action frequencies at each of our nodes (one walk), the reach mass there, and the
    most-played action of each combo at our first decision."""
    paths, freqs, mass = [], [], []
    first: dict = {}

    def visit(path: tuple) -> None:
        raw = client._call("POST", "/api/node", {"path": _steps(path)})
        kind = raw["node_type"]
        if kind == "terminal":
            return
        if kind == "chance":
            for card in spread(raw.get("available_cards") or [], max_cards):
                visit(path + (("card", card),))
            return
        if raw["player"] == hero:
            hands = raw["players"][hero]["hands"]
            w = np.array([h["weight"] * h["reach"] for h in hands])
            paths.append(path)
            freqs.append(node_freqs(raw, hero))
            mass.append(w.sum())
            if not first:
                first.update(
                    {h["combo"]: (int(np.argmax(h["strategy"])), h["weight"] * h["reach"]) for h in hands}
                )
        for i in range(len(raw["actions"])):
            visit(path + (("action", i),))

    visit(())
    return paths, freqs, np.array(mass), first


def compare(a, b):
    paths_a, fa, ma, ha = a
    paths_b, fb, _, hb = b
    assert paths_a == paths_b
    w = ma / max(ma.sum(), 1e-12)
    move = float(sum(wi * np.abs(x - y).mean() for wi, x, y in zip(w, fa, fb, strict=True)) * 100)
    tot = sum(v[1] for v in ha.values()) or 1
    flip = sum(v[1] for k, v in ha.items() if hb.get(k, v)[0] != v[0]) / tot * 100
    return round(move, 2), round(flip, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bots", default="nit,tag,lag,station,maniac,passive")
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument(
        "--reads",
        default=None,
        help="checkpoint prefix, e.g. experiments/trust-max/TM-T-s0. (uses <prefix><bot>.partial.json)",
    )
    ap.add_argument("--boards", type=int, default=len(BOARDS))
    ap.add_argument("--shift", type=float, default=0.10)
    ap.add_argument("--trusts", default="0.3,0.6")
    ap.add_argument("--max-cards", type=int, default=4)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--resolve-iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gtopen-url", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    server = None
    if args.gtopen_url:
        client = GTOpenClient(args.gtopen_url)
    else:
        server = GTOpenServer()
        client = server.__enter__()
    try:
        pf = PreflopSolution.solve(client, PreflopGame.heads_up(100))
        # (preflop line, bot's postflop player 0 = BB / 1 = SB, preflop aggressor, label)
        spots = [
            ((2, 1), 0, 1, "raised, bot BB caller"),
            ((2, 1), 1, 1, "raised, bot SB raiser"),
            ((1, 0), 0, None, "limped, bot BB"),
            ((1, 0), 1, None, "limped, bot SB"),
        ]
        rows = []
        for bot in args.bots.split(","):
            tr = bot_read(bot, args.hands, args.seed, args.reads)
            base = tr.targets()
            for line, villain, aggr, role in spots:
                ex = pf.node(line).export
                oop, ip = ex["range_oop"], ex["range_ip"]
                pot = 2 * ex["pot_bb"]  # chips at 1/2 blinds
                stack = 2 * ex["eff_stack_bb"]
                hero = 1 - villain
                for board in BOARDS[: args.boards]:
                    for trust in (float(x) for x in args.trusts.split(",")):
                        t0 = time.monotonic()
                        views, locked = {}, {}
                        for arm, tg in (
                            ("gto", None),
                            ("read", base),
                            ("plus", shifted(base, args.shift)),
                            ("minus", shifted(base, -args.shift)),
                        ):
                            StreetSolve.solve(client, board, oop, ip, pot, stack, TURN_RIVER_TREE, args.iters)
                            if tg is not None:
                                nodes = villain_nodes(client, villain, aggr, max_cards=args.max_cards)
                                rep = apply_locks(client, nodes, tg, check=0)
                                locked[arm] = rep.locked
                                if rep.locked:
                                    client._call("POST", "/api/trust", {"trust": trust})
                                    client.solve(max_iterations=args.resolve_iters, target_exploit_pct=0.5)
                            views[arm] = hero_view(client, hero, args.max_cards)
                        row = {
                            "bot": bot,
                            "bot_role": role,
                            "board": "".join(board),
                            "trust": trust,
                            "exploit": compare(views["gto"], views["read"]),
                            "plus": compare(views["read"], views["plus"]),
                            "minus": compare(views["read"], views["minus"]),
                            "plus_vs_minus": compare(views["plus"], views["minus"]),
                            "locked": locked,
                            "seconds": round(time.monotonic() - t0, 1),
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"args": vars(args), "rows": rows}, f, indent=1)
    finally:
        if server is not None:
            server.__exit__(None, None, None)


if __name__ == "__main__":
    main()

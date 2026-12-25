"""Measure how people play and sort them into the six styles of the ``_v3`` bots.

Reads the hands of ``.phhs`` files (HandHQ hands of doi:10.5281/zenodo.10796885), sorts every
player with enough hands into a style by how loose and how aggressive he is compared with the
others, and writes one :class:`~apai.modeling.human_style.StyleTally` per style, sums only, no names:

    python scripts/human_styles.py hu/*.phhs --out human_styles.json

``--players N`` also writes the N players with the most hands one by one, as ``p01``, ``p02`` and so on
with the style nearest to each, their hands split in two halves to test a fit on the other half. ``--seats 6`` reads the hands dealt to
six players instead of the heads-up ones.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.core.types import HandHistory
from apai.data.phh import read_hands
from apai.features.roles import role_actions
from apai.modeling.human_style import StyleTally, decisions

STREETS = ("flop", "turn", "river")
ROLES = ("aggressor", "caller", "limped")
FACING = [(s, r, "facing_bet") for s in STREETS for r in ROLES]
# name: (situations, counted labels: 0 fold, 1 check or call, 2 bet or raise)
FEATURES = {
    "vpip": ([("preflop", "preflop", s) for s in ("open", "vs_limp")], (1, 2)),
    "open": ([("preflop", "preflop", s) for s in ("open", "vs_limp")], (2,)),
    "bb_fold": ([("preflop", "preflop", "vs_open")], (0,)),
    "3bet": ([("preflop", "preflop", "vs_open")], (2,)),
    "fold_3bet": ([("preflop", "preflop", "vs_3bet")], (0,)),
    "cbet_flop": ([("flop", "aggressor", "no_bet")], (2,)),
    "cbet_turn": ([("turn", "aggressor", "no_bet")], (2,)),
    "cbet_river": ([("river", "aggressor", "no_bet")], (2,)),
    "probe": ([(s, "caller", "probe") for s in STREETS], (2,)),
    "limped_bet": ([(s, "limped", "no_bet") for s in STREETS], (2,)),
    "raise_bet": (FACING, (2,)),
    "fold_flop": (FACING[:3], (0,)),
    "fold_turn": (FACING[3:6], (0,)),
    "fold_river": (FACING[6:], (0,)),
}
LOOSE = {"vpip": 1, "bb_fold": -1, "fold_flop": -1, "fold_turn": -1, "fold_river": -1, "fold_3bet": -0.5}
ACTIVE = {"open": 1, "vpip": -0.5, "3bet": 1, "cbet_flop": 1, "cbet_turn": 1, "cbet_river": 1}
ACTIVE |= {"probe": 1, "raise_bet": 1, "limped_bet": 1}


CENTRES = {
    "maniac": (0.88, 0.94),
    "nit": (0.09, 0.3),
    "tag": (0.36, 0.82),
    "lag": (0.7, 0.82),
    "station": (0.9, 0.22),
    "passive": (0.39, 0.1),
}


def style(loose: float, active: float) -> str | None:
    """Style from the rank (0 to 1) of a player's looseness and activity among all players."""
    if loose > 0.75 and active > 0.88:
        return "maniac"
    if loose < 0.18 and active < 0.6:
        return "nit"
    if 0.18 <= loose < 0.55 and active > 0.65:
        return "tag"
    if 0.55 <= loose < 0.85 and active > 0.65:
        return "lag"
    if loose > 0.8 and active < 0.45:
        return "station"
    if 0.18 <= loose < 0.6 and active < 0.2:
        return "passive"
    return None


def hands(path: str, seats: int, part: int, parts: int):
    with open(path, encoding="utf-8") as fh:
        yield from read_hands(fh, seats, part, parts)


def deep(h: HandHistory, depth: tuple[float, float]) -> list[int]:
    """Seats whose stack is in range: the effective stack heads-up, else their own."""
    stacks = [min(h.starting_stacks)] * 2 if h.n_players == 2 else h.starting_stacks
    return [s for s, x in enumerate(stacks) if depth[0] <= x / h.big_blind <= depth[1]]


def count_players(job: tuple) -> dict[str, dict]:
    path, seats, part, parts, depth = job
    out: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    room = Path(path).stem
    for h in hands(path, seats, part, parts):
        names = {h.players[s] for s in deep(h, depth)}
        for p in names:
            out[f"{room}:{p}"]["hands"][0] += 1
        for r in role_actions(h) if names else ():
            if r.player in names:
                out[f"{room}:{r.player}"][r.street, r.role, r.situation][r.label] += 1
    return {p: dict(v) for p, v in out.items()}


def tally_groups(job: tuple) -> dict[str, StyleTally]:
    """Tallies by group. ``groups`` names the groups of a player; one ending in ``|`` is split in two halves."""
    path, seats, part, parts, depth, groups, strength_every = job
    out = defaultdict(StyleTally)
    room, rng = Path(path).stem, random.Random(part)
    for i, h in enumerate(hands(path, seats, part, parts)):
        known = [(s, g) for s in deep(h, depth) for g in groups.get(f"{room}:{h.players[s]}", ())]
        if not known:
            continue
        done = decisions(h)
        for seat, g in known:
            mine = [d for d in done if d.seat == seat]
            if g.endswith("|"):
                out[g + "ab"[i % 2]].add(mine, h, seat, rng)
            else:
                out[g].add(mine, h, seat, rng, strength=i % strength_every == 0)
    return dict(out)


def sort_players(players: dict[str, dict], min_hands: int) -> dict[str, tuple[float, float]]:
    """Rank of looseness and of activity (0 to 1) of every player with enough hands."""
    names = [p for p, v in players.items() if v["hands"][0] >= min_hands]
    cols = {}
    for f, (cells, labels) in FEATURES.items():
        c = np.array([np.sum([players[p].get(s, (0, 0, 0)) for s in cells], axis=0) for p in names])
        hit, n = c[:, labels].sum(axis=1), c.sum(axis=1)
        share = (hit + 10 * hit.sum() / n.sum()) / (n + 10)
        cols[f] = (share - share.mean()) / share.std()

    def rank(weights: dict[str, float]) -> np.ndarray:
        return sum(w * cols[f] for f, w in weights.items()).argsort().argsort() / len(names)

    return dict(zip(names, zip(rank(LOOSE), rank(ACTIVE), strict=True), strict=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seats", type=int, default=2, help="hands dealt to this many players")
    ap.add_argument("--min-hands", type=int, default=300, help="per player, to be given a style")
    ap.add_argument("--depth", type=float, nargs=2, default=(70, 160), help="effective stack, bb")
    ap.add_argument("--strength-every", type=int, default=2, help="rate shown cards in 1 of N hands")
    ap.add_argument("--players", type=int, default=0, help="also the N players with the most hands")
    ap.add_argument("--players-out", default="human_players.json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    parts = 4
    jobs = [(f, args.seats, k, parts, tuple(args.depth)) for f in args.files for k in range(parts)]
    jobs.sort(key=lambda j: -Path(j[0]).stat().st_size)
    with Pool(args.workers) as pool:
        players: dict[str, dict] = {}
        for got in pool.imap_unordered(count_players, jobs):
            for p, cells in got.items():
                mine = players.setdefault(p, {})
                for c, v in cells.items():
                    mine[c] = [x + y for x, y in zip(mine.get(c, (0, 0, 0)), v, strict=True)]
        ranks = sort_players(players, args.min_hands)
        groups = {p: [g] for p, r in ranks.items() if (g := style(*r)) is not None}
        count = Counter(g for (g,) in groups.values())
        single = {}
        for k, p in enumerate(sorted(ranks, key=lambda p: -players[p]["hands"][0])[: args.players]):
            near = min(CENTRES, key=lambda c: np.hypot(*np.subtract(CENTRES[c], ranks[p])))
            single[f"p{k + 1:02d}"] = near
            groups.setdefault(p, []).append(f"p{k + 1:02d}|")
        total: dict[str, StyleTally] = defaultdict(StyleTally)
        for got in pool.imap_unordered(tally_groups, [(*j, groups, args.strength_every) for j in jobs]):
            for g, t in got.items():
                total[g].merge(t)
    if single:
        halves = {
            p: {"near": near, "a": vars(total[f"{p}|a"]), "b": vars(total[f"{p}|b"])}
            for p, near in single.items()
        }
        Path(args.players_out).write_text(json.dumps(halves), encoding="utf-8")
    out = {s: {"players": count[s], **vars(total[s])} for s in sorted(count)}
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    for s, t in out.items():
        print(f"{s:8s} {t['players']:4d} players {t['hands']:7d} hands")


if __name__ == "__main__":
    main()

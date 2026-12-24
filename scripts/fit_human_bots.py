"""Fit the ``_v3`` bots to the measured play of people (``scripts/human_styles.py``).

The bots play each other for some rounds. After each round every threshold is moved to the quantile of
the strengths the bot held in that situation that gives the measured share of folds and
raises, and the bluff and slow-play rates are scaled until the hands shown down look like theirs:

    python scripts/fit_human_bots.py human_styles.json --out src/apai/agents/human_v3.json

``--players human_players.json`` then fits one bot per single player (``p01_v3``), who meets the six
styles. Where he played little, the numbers of the style nearest to him fill the gap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.agents.human_like import HumanAgent
from apai.env import Table, TableConfig
from apai.modeling.human_style import SIZE_EDGES, STRENGTH_BINS, StyleTally

STYLES = ("nit", "tag", "lag", "station", "maniac", "passive")
KINDS = [f"{s}|{k}" for s in ("flop", "turn", "river") for k in ("bet", "raise")]
SIZE_KINDS = ["open", "iso", "3bet", "4bet", *KINDS]
OWN_WEIGHT = 30.0  # best of 10 to 1000 at predicting the other half of a player's hands
MIN_LOG = 40  # strengths needed before a cell gets its own thresholds


def logit(p: float) -> float:
    p = min(max(p, 0.002), 0.998)
    return math.log(p / (1 - p))


def shares(counts: list[int], prior: tuple[float, float, float], weight: float = 5.0) -> list[float]:
    n = sum(counts) + weight
    return [(c + weight * p) / n for c, p in zip(counts, prior, strict=True)]


def target_cells(t: dict) -> dict[str, tuple[float, float]]:
    """cell -> (fold share, bet or raise share). The size of the bet faced shifts both shares of
    a situation by the same log odds for every role."""
    out = {}
    for key, counts in t["spots"].items():
        street, _, situation = key.split("|")
        if not situation.startswith("facing"):
            fold, _, press = shares(counts, (0.0, 0.5, 0.5))
            out[key] = (fold, press)
            continue
        rows = t["faced"][f"{street}|{situation}"]
        total = shares([sum(c) for c in zip(*rows, strict=True)], (0.4, 0.5, 0.1))
        mine = shares(counts, total, 20)
        for b in range(len(SIZE_EDGES) + 1):
            row = shares(rows[b], total, 20)
            fold, press = (
                1 / (1 + math.exp(-(logit(mine[i]) + logit(row[i]) - logit(total[i])))) for i in (0, 2)
            )
            out[f"{key}|{b}"] = (fold, min(press, 0.98 - fold))
    return out


def blend(player: dict, style: dict, weight: float = OWN_WEIGHT) -> dict:
    """Counts of one player (both halves) plus ``weight`` decisions per situation like his style."""

    def add(own: list[list[int]], like: list[int], w: float) -> list[float]:
        n = max(sum(like), 1)
        return [sum(x) + w * y / n for *x, y in zip(*own, like, strict=True)]

    halves = [player["a"], player["b"]]
    out: dict = {"spots": {}, "faced": {}, "shown": {}, "jams": {}, "sizes": {}}
    for field in ("spots", "shown"):
        for k, like in style[field].items():
            own = [h[field].get(k, [0] * len(like)) for h in halves]
            out[field][k] = add(own, like, weight)
    for k, rows in style["faced"].items():
        own = [h["faced"].get(k, [[0] * 3 for _ in rows]) for h in halves]
        out["faced"][k] = [add([o[b] for o in own], like, weight) for b, like in enumerate(rows)]
    for k, rows in style["jams"].items():
        own = [h["jams"].get(k, [[0, 0] for _ in rows]) for h in halves]
        out["jams"][k] = [
            [sum(o[b][i] for o in own) + weight * like[i] / max(like[1], 1) for i in (0, 1)]
            for b, like in enumerate(rows)
        ]
    for k, like in style["sizes"].items():
        own = [x for h in halves for x in h["sizes"].get(k, [])]
        out["sizes"][k] = own + like[:: max(len(like) // int(weight), 1)]
    return out


def sizes_of(t: dict) -> dict:
    sizes, jams = {}, {}
    for kind in SIZE_KINDS:
        s = t["sizes"].get(kind) or [0.7]
        sizes[kind] = [round(float(x), 3) for x in np.quantile(s, np.linspace(0.025, 0.975, 20))]
        rows = t["jams"].get(kind, [[0, 0]] * 3)
        jams[kind] = [round((k + p) / (n + 1), 4) for (k, n), p in zip(rows, (0.9, 0.4, 0.0), strict=True)]
    return {"sizes": sizes, "jams": jams}


def start_params(t: dict) -> dict:
    """Thresholds to begin the fit with, and sizes straight from the measurement."""
    cells = {k: [f, 1 - p] for k, (f, p) in target_cells(t).items()}
    return {
        "cells": cells,
        "bluff": {},
        "slow": dict.fromkeys(KINDS, 0.15),
        "bluff_share": dict.fromkeys(KINDS, 0.2),
        **sizes_of(t),
    }


def play(job: tuple) -> tuple[dict, dict]:
    """Bots in ``params`` each meet a random bot of ``pool``; tallies and logs of the first ones."""
    params, pool, hands, seed, strength_every = job
    warnings.simplefilter("ignore")
    rng = random.Random(seed)
    names, others = list(params), list(pool)
    me = {n: HumanAgent(params[n], name=n, seed=rng.randrange(2**31)) for n in names}
    opp = {n: HumanAgent(pool[n], name=n + "'", seed=rng.randrange(2**31)) for n in others}
    for a in me.values():
        a.log = []
    tally = {n: StyleTally() for n in names}
    table = Table(TableConfig(n_players=2, starting_stack=200))
    for h in range(hands):
        x, y = me[names[h % len(names)]], opp[rng.choice(others)]
        seats = [x, y] if rng.random() < 0.5 else [y, x]
        hist = table.play_hand(seats, deck_seed=rng.randrange(2**31))
        tally[x.name].observe(hist, seats.index(x), rng, h // len(names) % strength_every == 0)
    logs = {}
    for n, a in me.items():
        logs[n] = defaultdict(list)
        for key, strength in a.log:
            logs[n][key].append(strength)
    return tally, logs


def simulate(params: dict, pool: dict, hands: int, seed: int, workers: int, strength_every: int = 1):
    parts = 4 * workers
    tally = {n: StyleTally() for n in params}
    logs: dict = {n: defaultdict(list) for n in params}
    with Pool(workers) as p:
        jobs = [(params, pool, hands // parts, seed * 1000 + k, strength_every) for k in range(parts)]
        for t, log in p.imap_unordered(play, jobs):
            for n in params:
                tally[n].merge(t[n])
                for key, v in log[n].items():
                    logs[n][key] += v
    return tally, logs


def shown_share(shown: dict, key: str, strong: bool) -> tuple[float, int]:
    bins = shown.get(key, [0] * STRENGTH_BINS)
    n = sum(bins)
    part = sum(bins[8:]) if strong else sum(bins[: STRENGTH_BINS // 2])
    return (part + 1) / (n + 5), n


def refit(params: dict, target: dict, tally: StyleTally, log: dict, everyone: dict) -> dict:
    """New parameters of one bot. ``log`` holds the strengths it had per cell, ``everyone`` those of all
    bots, used where one bot has seen too little."""
    out = json.loads(json.dumps(params))
    for kind in KINDS:
        street, act = kind.split("|")
        passive = "check" if act == "bet" else "call"
        for field, key, strong in (("bluff_share", kind, False), ("slow", f"{street}|{passive}", True)):
            want, _ = shown_share(target["shown"], key, strong)
            got, n = shown_share(tally.shown, key, strong)
            if n >= MIN_LOG:
                moved = params[field][kind] * (want / got) ** 0.7
                out[field][kind] = round(min(max(moved, 0.005), 0.7), 4)
    pooled = defaultdict(list)
    for key, v in log.items():
        street, _, situation, *size = key.split("|")
        pooled[(street, situation, *size)] += v
        pooled[street, situation] += v
    for key, (fold, press) in target_cells(target).items():
        street, _, situation, *size = key.split("|")
        options = (
            log.get(key, []),
            pooled[(street, situation, *size)],
            everyone.get(key, []),
            pooled[street, situation],
        )
        held = next((v for v in options if len(v) >= MIN_LOG), None)
        if held is None:
            continue
        bluff = slow = 0.0
        if street != "preflop":
            kind = f"{street}|{'raise' if size else 'bet'}"
            bluff, slow = out["bluff_share"][kind] * press, out["slow"][kind]
        strong = min((press - bluff) / (1 - slow), 0.97)
        weak = min(fold + bluff, 1 - strong)
        cut = [float(x) for x in np.quantile(held, [weak, 1 - strong])]
        out["cells"][key] = [round(x, 4) for x in cut]
        out["bluff"][key] = round(bluff / max(weak if size else 1 - strong, 1e-6), 4)
    return out


def fit(targets: dict, rounds: int, hands: int, workers: int, pool: dict | None = None, start=None) -> dict:
    params = start or {n: start_params(t) for n, t in targets.items()}
    past: list[dict] = []  # the last rounds together, for situations that are rare
    for r in range(rounds):
        tally, logs = simulate(params, pool or params, hands, r + 1, workers)
        past = [*past, logs][-1 if r < 2 else -3 :]
        logs = {n: defaultdict(list) for n in params}
        everyone = defaultdict(list)
        for n in params:
            for old in past:
                for key, v in old[n].items():
                    logs[n][key] += v
                    everyone[key] += v
        params = {n: refit(params[n], targets[n], tally[n], logs[n], everyone) for n in params}
        print(
            f"round {r + 1}: mean miss {np.mean([miss(targets[n], tally[n]) for n in params]):.3f}",
            flush=True,
        )
    return params


def miss(target: dict, tally: StyleTally) -> float:
    """Mean gap of the action shares, over situations weighted by how often people were there."""
    gap = weight = 0.0
    for key, counts in target["spots"].items():
        got = tally.spots.get(key)
        if got and sum(got) >= 30 and sum(counts) >= 30:
            w = sum(counts)
            a, b = np.array(counts) / w, np.array(got) / sum(got)
            gap += w * np.abs(a - b).sum() / 2
            weight += w
    return gap / max(weight, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default="_v3")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--hands", type=int, default=60000, help="per round, all bots together")
    ap.add_argument("--check-out", default="", help="write the tallies of the fitted bots here")
    ap.add_argument("--players", default="", help="also one bot per player of this file")
    ap.add_argument("--player-rounds", type=int, default=4)
    ap.add_argument("--player-hands", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    params = fit(targets, args.rounds, args.hands, args.workers)
    if args.players:
        people = json.loads(Path(args.players).read_text(encoding="utf-8"))
        own = {n: blend(p, targets[p["near"]]) for n, p in people.items()}
        begin = {n: {**params[p["near"]], **sizes_of(own[n])} for n, p in people.items()}
        params |= fit(own, args.player_rounds, args.player_hands, args.workers, pool=params, start=begin)
        targets |= own
    named = {n + args.suffix: p for n, p in params.items()}
    Path(args.out).write_text(json.dumps(named, separators=(",", ":")) + "\n", encoding="utf-8")
    if args.check_out:
        styles = {n: params[n] for n in STYLES}
        tally, _ = simulate(params, styles, 2 * args.hands, 99, args.workers)
        Path(args.check_out).write_text(json.dumps({n: vars(t) for n, t in tally.items()}), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Paired B − A for two ring_vs_bots.py runs on the same seed and lineups.

  python scripts/compare_ring.py experiments/.../TAG6.json experiments/.../G6.json

The unit is the deck (dealt once per seat, so all of the hero's hands on it): the
difference of the hero's chips on that deck between the two arms. Prints per lineup and
pooled bb/100 with a normal 95% CI over decks, and a bootstrap CI for the pooled mean.

Stops when the arms are not a fair pair: other seeds, stacks or bots (a lineup's name can
stay while its bots change), or a run that is not finished (``--allow-partial`` for an early
look).
"""

from __future__ import annotations

import argparse
import json
import math
import random

from apai.eval.pairing import NotAPair, check_complete, check_settings
from apai.eval.plans import PLANS, Rule, verdict

SLOWEST = 10.0  # mean seconds per decision that a table can wait


def deck_sums(chips: list[int], n: int) -> list[int]:
    return [sum(chips[i : i + n]) for i in range(0, len(chips) - len(chips) % n, n)]


def stats(diffs: list[float], n: int, bb: int = 2) -> tuple[float, float]:
    m = sum(diffs) / len(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / max(len(diffs) - 1, 1))
    k = 100 / (n * bb)  # chips per deck -> bb/100 hands
    return m * k, 1.96 * sd / math.sqrt(len(diffs)) * k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--from-deck", type=int, default=0, help="skip the first decks of every lineup")
    ap.add_argument("--allow-partial", action="store_true", help="compare the decks both arms have so far")
    ap.add_argument("--plan", choices=PLANS, default=None, help="take the adoption rule from this plan")
    args = ap.parse_args()
    ra, rb = json.load(open(args.a, encoding="utf-8")), json.load(open(args.b, encoding="utf-8"))
    check_settings(ra["settings"], rb["settings"], f"{args.a} and {args.b}")
    la = {m["lineup"]: m for m in ra["lineups"]}
    lb = {m["lineup"] for m in rb["lineups"]}
    check_complete(len(la), len(lb), len(la.keys() & lb), "lineups", args.allow_partial)
    pooled: list[float] = []
    n = None
    for m in rb["lineups"]:
        other = la.get(m["lineup"])
        if other is None:
            continue
        if other["bots"] != m["bots"]:
            raise NotAPair(f"lineup {m['lineup']}: other bots, {other['bots']} vs {m['bots']}")
        n = 1 + len(m["bots"])
        da, db = deck_sums(other["hero_chips_per_hand"], n), deck_sums(m["hero_chips_per_hand"], n)
        k = min(len(da), len(db))
        check_complete(len(da), len(db), k, f"lineup {m['lineup']} decks", args.allow_partial)
        diffs = [db[i] - da[i] for i in range(args.from_deck, k)]
        mean, ci = stats(diffs, n)
        print(f"{m['lineup']:6s} B − A {mean:+8.1f} ±{ci:.1f} bb/100  ({len(diffs)} decks)")
        pooled += diffs
    if not pooled or n is None:
        raise NotAPair(f"no decks from {args.from_deck} on")
    mean, ci = stats(pooled, n)
    rng = random.Random(0)
    k = 100 / (n * 2)
    boots = sorted(sum(rng.choices(pooled, k=len(pooled))) / len(pooled) * k for _ in range(args.boot))
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot)]
    print(
        f"pooled B − A {mean:+8.1f} ±{ci:.1f} bb/100  [{mean - ci:.1f}, {mean + ci:.1f}]  bootstrap [{lo:.1f}, {hi:.1f}]"
    )
    if args.allow_partial:
        print("decision: none, an early look")
        return
    result = verdict(mean, ci, PLANS[args.plan].rule if args.plan else Rule.NOT_WORSE)
    slow = max(m.get("mean_decide_seconds", 0) for m in rb["lineups"])
    if slow > SLOWEST:
        result |= {"met": False, "next": f"live stays as it is: {slow:.1f} s per decision, limit {SLOWEST:g}"}
    print("decision:", json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except NotAPair as e:
        raise SystemExit(str(e)) from None

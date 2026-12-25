"""Paired B − A for two ring_vs_bots.py runs on the same seed and lineups.

  python scripts/compare_ring.py experiments/.../TAG6.json experiments/.../G6.json

The unit is the deck (dealt once per seat, so all of the hero's hands on it): the
difference of the hero's chips on that deck between the two arms. Prints per lineup and
pooled bb/100 with a normal 95% CI over decks, and a bootstrap CI for the pooled mean.
"""

from __future__ import annotations

import argparse
import json
import math
import random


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
    args = ap.parse_args()
    ra, rb = json.load(open(args.a, encoding="utf-8")), json.load(open(args.b, encoding="utf-8"))
    la = {m["lineup"]: m for m in ra["lineups"]}
    pooled: list[float] = []
    n = None
    for m in rb["lineups"]:
        other = la.get(m["lineup"])
        if other is None:
            continue
        n = 1 + len(m["bots"])
        da, db = deck_sums(other["hero_chips_per_hand"], n), deck_sums(m["hero_chips_per_hand"], n)
        k = min(len(da), len(db))
        diffs = [db[i] - da[i] for i in range(args.from_deck, k)]
        mean, ci = stats(diffs, n)
        print(f"{m['lineup']:6s} B − A {mean:+8.1f} ±{ci:.1f} bb/100  ({len(diffs)} decks)")
        pooled += diffs
    if not pooled or n is None:
        raise SystemExit("no common lineups")
    mean, ci = stats(pooled, n)
    rng = random.Random(0)
    k = 100 / (n * 2)
    boots = sorted(sum(rng.choices(pooled, k=len(pooled))) / len(pooled) * k for _ in range(args.boot))
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot)]
    print(
        f"pooled B − A {mean:+8.1f} ±{ci:.1f} bb/100  [{mean - ci:.1f}, {mean + ci:.1f}]  bootstrap [{lo:.1f}, {hi:.1f}]"
    )


if __name__ == "__main__":
    main()

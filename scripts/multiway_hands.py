"""Paired B − A on the hands where three or more players see the flop, the hero among them.

  python scripts/multiway_hands.py R5.s5.hands.jsonl M5.s5.hands.jsonl

Two ring_vs_bots.py runs on the same seed, lineup and --save-hands. A hand counts if it is such
a hand in either run. The unit of the interval is the deck. Prints bb per multiway hand, the
part of the whole match's difference that comes from these hands, and the time per decision.
"""

from __future__ import annotations

import argparse
import json
import math


def load(path: str) -> dict[int, dict]:
    """By play order; a restart may have written a hand twice, the last one counts."""
    with open(path, encoding="utf-8") as f:
        return {h["index"]: h for h in map(json.loads, f)}


def multiway(hand: dict, hero: str = "hero") -> bool:
    if len(hand["board"]) < 3:
        return False
    folded = {seat for street, seat, kind, *_ in hand["actions"] if street == "preflop" and kind == "fold"}
    return len(hand["players"]) - len(folded) >= 3 and hand["players"].index(hero) not in folded


def compare(a: dict[int, dict], b: dict[int, dict], bb: int = 2) -> dict:
    both = sorted(a.keys() & b.keys())
    n = len(a[both[0]]["players"])
    decks: dict[int, list[float]] = {}
    hands = 0
    total = 0.0
    for i in both:
        x, y = a[i], b[i]
        if x["hole_cards"] != y["hole_cards"] or x["players"] != y["players"]:
            raise SystemExit(f"hand {i} was dealt differently: not the same match")
        diff = (y["payoffs"][y["players"].index("hero")] - x["payoffs"][x["players"].index("hero")]) / bb
        total += diff
        if multiway(x) or multiway(y):
            hands += 1
            decks.setdefault(i // n, []).append(diff)
    sums = [sum(d) for d in decks.values()]
    mean = sum(sums) / max(hands, 1)
    # ratio estimate: spread of each deck around its number of hands × the mean
    var = sum((sum(d) - len(d) * mean) ** 2 for d in decks.values())
    return {
        "hands": len(both),
        "multiway_hands": hands,
        "bb_per_multiway_hand": mean,
        "ci95": 1.96 * math.sqrt(var) / max(hands, 1),
        "multiway_bb_per_100": 100 * sum(sums) / len(both),
        "total_bb_per_100": 100 * total / len(both),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    r = compare(a, b)
    print(
        f"{r['multiway_hands']} multiway hands of {r['hands']}: B − A "
        f"{r['bb_per_multiway_hand']:+.2f} ±{r['ci95']:.2f} bb per multiway hand"
    )
    print(
        f"whole match {r['total_bb_per_100']:+.1f} bb/100, from these hands {r['multiway_bb_per_100']:+.1f}"
    )
    for name, run in (("A", a), ("B", b)):
        rows = [h["counters"] for h in run.values() if h["counters"].get("decisions")]
        each = [c.get("decide_seconds", 0) / c["decisions"] for c in rows]
        if each:
            print(
                f"{name}: {sum(each) / len(each):.2f} s per decision, slowest hand {max(each):.1f} s on average"
            )


if __name__ == "__main__":
    main()

"""In which situations does one arm of a finished match win or lose against the other?

Takes the hands of both arms and the per-hand scores of ``compare_less_luck.py --scores``. A hand belongs to
the situation at the first action that differs. Many situations are looked at, so some look bad by
chance: they are found on one seed and confirmed on the other (rules in docs/phase12-low-variance-compare.md)::

    python scripts/diag_where.py scores.jsonl --a human-bots/G3 --b human-bots/L3 --find s0 --confirm s10
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy.stats import t as student

READ_AGE = (
    (200, "reads from 50-199 hands"),
    (600, "reads from 200-599 hands"),
    (10**9, "reads from 600+ hands"),
)


def change(hand: dict, k: int) -> str:
    """The k-th action by name, bets by size as a share of the pot."""
    pot = sum(a[3] for a in hand["actions"][:k])
    _, _, kind, amount, _, all_in = hand["actions"][k]
    if kind not in ("bet", "raise"):
        return kind
    if all_in:
        return f"all-in {kind}"
    if kind == "raise":
        return kind
    share = amount / pot
    return "small bet" if share < 0.5 else "mid bet" if share <= 1 else "big bet"


def situations(a: dict, b: dict, me: int, bot: str) -> list[str]:
    """Names of the situation in which ``b`` first acts differently from ``a``, one per cut."""
    pairs = zip(a["actions"], b["actions"], strict=False)
    k = next(i for i, (x, y) in enumerate(pairs) if x != y)
    if a["actions"][k][1] != me:
        return ["the bot differs first"]
    street = a["actions"][k][0]
    before = a["actions"][:k]
    preflop = [x for x in before if x[0] == "preflop" and x[2] == "raise"]
    here = [x[2] for x in before if x[0] == street and x[2] in ("bet", "raise")]
    faced = ("nothing", "a bet", "a raise")[min(len(here) + (street == "preflop"), 2)]
    if street == "preflop":
        role, pot = "preflop", ("unraised", "raised", "3-bet", "4-bet or more")[min(len(preflop), 3)]
    else:
        role = "limped pot" if not preflop else "aggressor" if preflop[-1][1] == me else "caller"
        pot = ("limped", "single raised", "3-bet", "4-bet or more")[min(len(preflop), 3)] + " pot"
    age = next(name for edge, name in READ_AGE if a["index"] < edge)
    seat = "button" if a["button"] == me else "big blind"
    return [
        f"1 {street}: {change(a, k)} -> {change(b, k)}",
        f"2 {street}, {role}, facing {faced}",
        f"3 {street}, {bot}",
        f"4 {street}, {pot}",
        f"5 {street}, {seat}",
        f"6 {street}, {age}",
    ]


def load(prefix: str, seed: str, bot: str) -> dict[int, dict]:
    lines = Path(f"{prefix}-{seed}.{bot}.hands.jsonl").read_text(encoding="utf-8").splitlines()
    return {h["index"]: h for h in map(json.loads, filter(str.strip, lines))}


def summary(xs: list[float], hands: int, bb: int) -> dict:
    """Mean per hand (bb), what it adds to the total (bb/100), t and the one-sided p of its sign."""
    n = len(xs)
    if n < 2:
        return {"n": n, "mean": 0.0, "total": 0.0, "t": 0.0, "p": 1.0}
    mean = sum(xs) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1) / n)
    t = mean / se if se else 0.0
    return {
        "n": n,
        "mean": mean / bb,
        "total": sum(xs) / hands * 100 / bb,
        "t": t,
        "p": float(student.sf(abs(t), n - 1)),
    }


def holm(ps: list[float]) -> list[float]:
    """Corrected p values in the given order."""
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", type=Path)
    ap.add_argument("--a", required=True, help="baseline, dir/tag without the seed")
    ap.add_argument("--b", required=True, help="compared arm, dir/tag without the seed")
    ap.add_argument("--find", default="s0")
    ap.add_argument("--confirm", default="s10")
    ap.add_argument("--min-hands", type=int, default=40)
    ap.add_argument("--big-blind", type=int, default=2)
    ap.add_argument("--all", action="store_true", help="print every situation, not only the candidates")
    args = ap.parse_args()

    names = [Path(p).name for p in (args.a, args.b)]
    score: dict[tuple, dict[str, float]] = defaultdict(dict)
    for line in args.scores.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        score[r["seed"], r["bot"], r["index"]][r["arm"]] = r["less_luck"]
    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    hands: dict[str, int] = defaultdict(int)
    files: dict[tuple, dict[int, dict]] = {}
    for (seed, bot, index), s in score.items():
        for prefix in (args.a, args.b):
            if (prefix, seed, bot) not in files:
                files[prefix, seed, bot] = load(prefix, seed, bot)
        a, b = (files[p, seed, bot][index] for p in (args.a, args.b))
        hands[seed] += 1
        if a["actions"] == b["actions"]:
            continue
        for name in ["0 all hands played differently", *situations(a, b, a["players"].index("gto"), bot)]:
            cells[seed][name].append(s[names[1]] - s[names[0]])

    found = {c: summary(x, hands[args.find], args.big_blind) for c, x in cells[args.find].items()}
    looked = {c: s for c, s in found.items() if s["n"] >= args.min_hands and not c.startswith("0")}
    print(f"{names[1]} - {names[0]}: {len(looked)} situations with {args.min_hands}+ hands on {args.find}")
    print("n, bb per hand, bb/100 of the total, t")

    def show(c: str) -> str:
        x, y = found[c], summary(cells[args.confirm][c], hands[args.confirm], args.big_blind)
        one = " | ".join(f"{s['n']:5d} {s['mean']:+7.2f} {s['total']:+7.1f} {s['t']:+5.1f}" for s in (x, y))
        return f"{c:62s} {one}"

    print(show("0 all hands played differently"))
    for sign, title in ((-1, "loses"), (1, "wins")):
        candidates = [c for c, s in looked.items() if s["t"] * sign >= 1.96]
        again = [summary(cells[args.confirm][c], hands[args.confirm], args.big_blind) for c in candidates]
        # a different sign on the second seed can never confirm
        ps = holm([s["p"] if s["t"] * sign > 0 else 1 - s["p"] for s in again])
        print(f"\n{title}: {len(candidates)} candidates; {args.find} | {args.confirm}, corrected p")
        for c, p in sorted(zip(candidates, ps, strict=True), key=lambda x: x[1]):
            print(f"{show(c)}  {p:.3f} {'CONFIRMED' if p < 0.05 else ''}")
    if args.all:
        print("\nall situations")
        for c in sorted(looked):
            print(show(c))


if __name__ == "__main__":
    main()

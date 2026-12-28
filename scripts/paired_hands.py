"""Where two arms of the same duplicate match differ, hand by hand.

Both files come from ``gto_vs_bots.py --save-hands`` with the same opponent and seed, so
hand ``index`` is the same deal in both. For every hand the chip difference (B minus A,
the GTO agent's payoff) is put in buckets:

* ``street``: the first street on which the two arms' action sequences differ
  ("same" when they never do, in which case the difference is 0);
* ``seat``: the GTO agent on the button (small blind) or in the big blind;
* ``offset``: whether arm B re-solved against the read in that hand (any ``offset_*``
  counter) and on which first street;
* ``fallback``: whether either arm fell back to the rule that hand;
* ``end``: how the hand ended in arm B (fold on a street, or showdown).

Each bucket reports hands, total chips and its share of the bb/100 difference, plus
the 95% interval of the per-hand mean in bb/100. Example::

    python scripts/paired_hands.py A.maniac.hands.jsonl B.maniac.hands.jsonl --from-deck 100
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

STREETS = ("preflop", "flop", "turn", "river")


def load(path: Path) -> dict[int, dict]:
    hands: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            hands[h["index"]] = h  # a resumed run can repeat a hand: keep the last
    return hands


def me(h: dict) -> int:
    return h["players"].index("gto")


def first_difference(a: dict, b: dict) -> str:
    for street in STREETS:
        sa = [x for x in a["actions"] if x[0] == street]
        sb = [x for x in b["actions"] if x[0] == street]
        if sa != sb:
            return street
    return "same"


def offset_street(h: dict) -> str:
    for street in ("flop", "turn", "river"):
        if h["counters"].get(f"offset_{street}"):
            return street
    return "none"


def ending(h: dict) -> str:
    folds = [x for x in h["actions"] if x[2] == "fold"]
    if folds:
        return f"fold_{folds[-1][0]}"
    return "showdown"


def buckets(a: dict, b: dict) -> dict[str, str]:
    seat = me(b)
    return {
        "street": first_difference(a, b),
        "seat": "button" if b["button"] == seat else "big_blind",
        "offset": offset_street(b),
        "fallback": "yes" if a["counters"].get("fallback") or b["counters"].get("fallback") else "no",
        "end": ending(b),
    }


def summary(diffs: list[float], total_hands: int, bb: int) -> dict:
    n = len(diffs)
    s = sum(diffs)
    mean = s / n if n else 0.0
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    return {
        "hands": n,
        "chips": s,
        # contribution to the overall bb/100 difference (sums to the total over a bucket kind)
        "share_bb_per_100": round(100 * s / bb / total_hands, 1),
        "mean_bb_per_100": round(100 * mean / bb, 1),
        "ci95_bb_per_100": round(100 * 1.96 * math.sqrt(var / n) / bb, 1) if n > 1 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="baseline arm (e.g. GTO)")
    ap.add_argument("b", type=Path, help="compared arm (e.g. offset)")
    ap.add_argument("--from-deck", type=int, default=0, help="skip decks before this (e.g. 100: no read yet)")
    ap.add_argument("--big-blind", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    common = sorted(i for i in a.keys() & b.keys() if i // 2 >= args.from_deck)
    for i in common:
        if a[i]["hole_cards"] != b[i]["hole_cards"]:
            raise SystemExit(f"hand {i}: different cards, the two files are not the same deals")
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    every = []
    for i in common:
        d = b[i]["payoffs"][me(b[i])] - a[i]["payoffs"][me(a[i])]
        every.append(d)
        for kind, value in buckets(a[i], b[i]).items():
            groups[kind][value].append(d)
    n = len(every)
    report = {
        "hands": n,
        "decks": n // 2,
        "total": summary(every, n, args.big_blind),
        "buckets": {
            kind: {v: summary(ds, n, args.big_blind) for v, ds in sorted(vals.items())}
            for kind, vals in groups.items()
        },
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

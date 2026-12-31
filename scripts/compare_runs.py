"""Paired B − A over whole runs: every opponent and seed, CI over decks.

Each run is a ``--save-hands`` output, ``<dir>/<tag>.<opponent>.hands.jsonl``. Pass one
``label=dir/tag`` per seed for each arm, in the same seed order::

    python scripts/compare_runs.py --a s0=trust-max/TM-T-s0 s10=trust-max/TM-T-s10 \\
        --b s0=size-reads/SZ-s0 s10=size-reads/SZ-s10 --from-deck 25

A deck is played twice (seats swapped), so the unit is the deck: its two hands' chip
difference for the GTO agent. Reports pooled, per opponent, per seed and per
opponent × seed, in bb/100 with a normal 95% CI and a bootstrap one for the pooled mean.
Also counts the agent's postflop bets/raises to at least ``--jam-bb`` big blinds per arm
and what those hands won.

Stops when the arms are not a fair pair: other cards, seeds or stacks, or a run that is not
finished (``--allow-partial`` for an early look).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from apai.eval.pairing import NotAPair, check_complete, check_settings
from apai.eval.plans import PLANS, V3, Rule, verdict


def load(path: Path) -> dict[int, dict]:
    hands: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            hands[h["index"]] = h
    return hands


def settings(run: str) -> dict:
    """The run's settings from ``<dir>/<tag>.json`` ({} while its first match is still going)."""
    path = Path(f"{run}.json")
    return json.loads(path.read_text(encoding="utf-8")).get("settings", {}) if path.exists() else {}


def me(h: dict) -> int:
    return h["players"].index("gto")


def big_bet(h: dict, chips: int) -> bool:
    seat = me(h)
    return any(
        a[0] != "preflop" and a[1] == seat and a[2] in ("bet", "raise") and (a[4] or a[3] or 0) >= chips
        for a in h["actions"]
    )


def stats(xs: list[float], per_deck_hands: int, bb: int) -> dict:
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    k = 100 / bb / per_deck_hands
    return {"decks": n, "mean": round(mean * k, 1), "ci95": round(1.96 * math.sqrt(var / n) * k, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="baseline runs, label=dir/tag per seed")
    ap.add_argument("--b", nargs="+", required=True, help="compared runs, label=dir/tag per seed")
    ap.add_argument("--opponents", default=",".join(V3))
    ap.add_argument("--from-deck", type=int, default=25, help="reads start at hand 50")
    ap.add_argument("--plan", choices=PLANS, default=None, help="take the adoption rule from this plan")
    ap.add_argument("--big-blind", type=int, default=2)
    ap.add_argument("--jam-bb", type=int, default=50)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--allow-partial", action="store_true", help="compare the hands both arms have so far")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if len(args.a) != len(args.b):
        raise SystemExit("--a and --b need one run per seed each")

    jam_chips = args.jam_bb * args.big_blind
    groups: dict[tuple[str, str], list[float]] = {}
    jams: dict = defaultdict(lambda: {"a_hands": 0, "a_chips": 0.0, "b_hands": 0, "b_chips": 0.0})
    for ra, rb in zip(args.a, args.b, strict=True):
        seed, pa = ra.split("=", 1)
        _, pb = rb.split("=", 1)
        check_settings(settings(pa), settings(pb), f"{pa} and {pb}")
        for opp in args.opponents.split(","):
            a = load(Path(f"{pa}.{opp}.hands.jsonl"))
            b = load(Path(f"{pb}.{opp}.hands.jsonl"))
            na, nb = (sum(i // 2 >= args.from_deck for i in hands) for hands in (a, b))
            common = [i for i in sorted(a.keys() & b.keys()) if i // 2 >= args.from_deck]
            check_complete(na, nb, len(common), f"{seed} {opp} hands", args.allow_partial)
            decks: dict[int, float] = defaultdict(float)
            for i in common:
                if a[i]["hole_cards"] != b[i]["hole_cards"]:
                    raise NotAPair(f"{seed} {opp} hand {i}: different cards")
                pa_, pb_ = a[i]["payoffs"][me(a[i])], b[i]["payoffs"][me(b[i])]
                decks[i // 2] += pb_ - pa_
                for arm, h, p in (("a", a[i], pa_), ("b", b[i], pb_)):
                    if big_bet(h, jam_chips):
                        jams[opp][f"{arm}_hands"] += 1
                        jams[opp][f"{arm}_chips"] += p
            # only decks with both hands in both arms
            full = [d for d in decks if all((2 * d + j) in a and (2 * d + j) in b for j in (0, 1))]
            groups[(opp, seed)] = [decks[d] for d in full]

    bb = args.big_blind
    pooled = [x for xs in groups.values() for x in xs]
    rng = random.Random(0)
    boots = sorted(
        sum(rng.choice(pooled) for _ in pooled) / len(pooled) * 100 / bb / 2 for _ in range(args.bootstrap)
    )
    report = {
        "pooled": stats(pooled, 2, bb)
        | {
            "bootstrap95": [
                round(boots[int(0.025 * len(boots))], 1),
                round(boots[int(0.975 * len(boots))], 1),
            ]
        },
        "per_opponent": {
            o: stats([x for (oo, _), xs in groups.items() if oo == o for x in xs], 2, bb)
            for o in args.opponents.split(",")
        },
        "per_seed": {
            s: stats([x for (_, ss), xs in groups.items() if ss == s for x in xs], 2, bb)
            for s in sorted({s for _, s in groups})
        },
        "per_opponent_seed": {f"{o}/{s}": stats(xs, 2, bb) for (o, s), xs in groups.items()},
        f"postflop_bets_ge_{args.jam_bb}bb": {
            o: {k: (round(v / bb, 1) if k.endswith("chips") else v) for k, v in d.items()}
            for o, d in jams.items()
        },
    }
    p = report["pooled"]
    if args.allow_partial:
        report["decision"] = "none: an early look"
    elif all(o.endswith("_v3") for o in args.opponents.split(",")):
        report["decision"] = "none here: against _v3 bots compare_less_luck.py decides (half the interval)"
    else:
        report["decision"] = verdict(
            p["mean"], p["ci95"], PLANS[args.plan].rule if args.plan else Rule.NOT_WORSE
        )
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    try:
        main()
    except NotAPair as e:
        raise SystemExit(str(e)) from None

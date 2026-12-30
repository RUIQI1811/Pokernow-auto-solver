"""Where an arm changed the agent's play: paired B − A at the first action that differs.

Both runs play the same deals with ``--hand-seeds``, so a hand goes the same way in both arms
until the agent first acts differently (the bot is reseeded per hand and sees the same
history). This script finds that first differing action in every hand and adds up the paired
B − A result (in bb) by where it happened and what changed, e.g.
``flop facing_bet@pot: call -> fold``.

Where the change was the agent's answer to a bot bet (call / fold / raise), it also reports
how strong the bot really was there: his all-in equity against the agent's hand on that
street's board (exact, over the cards still to come). A fold that the bot's hand did not
deserve shows up as a low bot equity on the ``call -> fold`` rows.

Also per arm: how the agent answered postflop bot bets (fold / call / raise per street) and
how often it bet when it could, split by preflop pot type.

    python scripts/diag_pf_reads.py <dir>/TM-T-s0 <dir>/PF-s0 --opponents maniac --from-deck 25
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

OPPONENTS = ("nit", "tag", "lag", "station", "maniac", "passive")
STREETS = ("preflop", "flop", "turn", "river")
RANKS = "23456789TJQKA"
DECK = [r + s for r in RANKS for s in "cdhs"]


def load(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            out[h["index"]] = h
    return out


def voluntary(h: dict) -> list[list]:
    return [a for a in h["actions"] if not a[2].startswith("post")]


def replay(h: dict) -> list[dict]:
    """Every voluntary action with the pot before it and the amount it faced."""
    street_bets: dict[int, float] = defaultdict(float)
    pot = 0.0
    cur = None
    out = []
    for a in h["actions"]:
        st, seat, kind, amount, to, _ = a
        if st != cur:
            cur = st
            street_bets = defaultdict(float)
        top = max(street_bets.values(), default=0.0)
        if not kind.startswith("post"):
            out.append(
                {
                    "street": st,
                    "seat": seat,
                    "kind": kind,
                    "to": to,
                    "pot": pot,
                    "facing": top - street_bets[seat],
                    "mine": street_bets[seat],
                }
            )
        before = street_bets[seat]
        if kind in ("bet", "raise") or kind.startswith("post"):
            new = float(to) if to else before + float(amount or 0)
        elif kind == "call":
            new = top if not amount else before + float(amount)
        else:
            new = before
        pot += new - before
        street_bets[seat] = new
    return out


def size_bucket(bet: float, pot: float) -> str:
    """A bet faced, as a share of the pot before it: 1/3, 1/2, 3/4, pot, big."""
    if pot <= 0:
        return "?"
    f = bet / pot
    for lim, name in ((0.4, "33"), (0.62, "50"), (0.87, "75"), (1.25, "pot")):
        if f <= lim:
            return name
    return "big"


def pot_type(h: dict, me: int) -> str:
    raises = [a for a in voluntary(h) if a[0] == "preflop" and a[2] == "raise"]
    if not raises:
        return "limped"
    who = "agent" if raises[-1][1] == me else "bot"
    return f"{who}_raised" if len(raises) == 1 else f"{who}_3bet+"


def board_at(h: dict, street: str) -> list[str]:
    n = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]
    return list(h["board"][:n])


_EVAL = None


def evaluator():
    global _EVAL
    if _EVAL is None:
        from phevaluator import evaluate_cards

        _EVAL = evaluate_cards
    return _EVAL


def equity(hero: list[str], villain: list[str], board: list[str]) -> float:
    """Exact all-in equity of ``hero`` against ``villain`` (ties half) over the runouts."""
    ev = evaluator()
    dead = set(hero) | set(villain) | set(board)
    stub = [c for c in DECK if c not in dead]
    won = n = 0.0
    for rest in itertools.combinations(stub, 5 - len(board)):
        b = board + list(rest)
        x, y = ev(*hero, *b), ev(*villain, *b)
        won += 1.0 if x < y else 0.5 if x == y else 0.0
        n += 1
    return won / n


def label(act: dict) -> str:
    k = act["kind"]
    if k in ("bet", "raise") and act["to"]:
        # chips beyond a call, as a share of the pot after the call
        extra = float(act["to"]) - act["mine"] - act["facing"]
        return f"{k}@{size_bucket(extra, act['pot'] + act['facing'])}"
    return k


def situation(act: dict) -> str:
    if act["facing"] > 0:
        return f"facing_bet@{size_bucket(act['facing'], act['pot'] - act['facing'])}"
    return "no_bet"


def line(r: list[dict], me: int, bb: float, payoff: float) -> str:
    """Compact action line in bb: ``F: g b2.0 m r8.0 g c | T: ...  => +12.0``."""
    parts, cur = [], None
    for x in r:
        if x["street"] != cur:
            cur = x["street"]
            parts.append(f"| {cur[0].upper()}:")
        k = x["kind"][0]
        amt = f"{float(x['to']) / bb:g}" if x["kind"] in ("bet", "raise") and x["to"] else ""
        parts.append(f"{'g' if x['seat'] == me else 'm'}{k}{amt}")
    return " ".join(parts)[2:] + f"  => {payoff / bb:+g}"


def ci(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    m = sum(xs) / n
    return 1.96 * math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", nargs="+", help="baseline runs, dir/tag (one per seed)")
    ap.add_argument("--b", nargs="+", required=True, help="new runs, dir/tag, same seed order")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--from-deck", type=int, default=0)
    ap.add_argument("--big-blind", type=float, default=2.0)
    ap.add_argument("--min-hands", type=int, default=5, help="divergence rows with fewer hands are pooled")
    ap.add_argument("--top", type=int, default=0, help="also list the N hands with the largest |B − A|")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if len(args.a) != len(args.b):
        raise SystemExit("one --b run per baseline run")

    bb = args.big_blind
    report: dict[str, dict] = {}
    for opp in args.opponents.split(","):
        rows: dict[str, list] = defaultdict(lambda: [0, 0.0, [], []])  # n, bb, bot eq, bot ahead
        by_pot: dict[str, list[float]] = defaultdict(list)
        answers = {arm: defaultdict(lambda: defaultdict(int)) for arm in "AB"}
        bets = {arm: defaultdict(lambda: [0, 0]) for arm in "AB"}  # (pot type, street) -> [bet, chances]
        coarse: dict[str, list] = defaultdict(lambda: [0, 0.0])
        biggest: list[dict] = []
        preflop_mismatch = 0
        same = 0
        for pa, pb in zip(args.a, args.b, strict=True):
            a = load(Path(f"{pa}.{opp}.hands.jsonl"))
            b = load(Path(f"{pb}.{opp}.hands.jsonl"))
            for i in sorted(a.keys() & b.keys()):
                if i // 2 < args.from_deck:
                    continue
                ha, hb = a[i], b[i]
                me = ha["players"].index("gto")
                bot = 1 - me
                d = (hb["payoffs"][me] - ha["payoffs"][me]) / bb
                pt = pot_type(ha, me)
                by_pot[pt].append(d)
                ra, rb = replay(ha), replay(hb)
                pfa = [x for x in ra if x["street"] == "preflop"]
                pfb = [x for x in rb if x["street"] == "preflop"]
                if [(x["seat"], x["kind"], x["to"]) for x in pfa] != [
                    (x["seat"], x["kind"], x["to"]) for x in pfb
                ]:
                    preflop_mismatch += 1
                for arm, r in (("A", ra), ("B", rb)):
                    for x in r:
                        if x["street"] == "preflop" or x["seat"] != me:
                            continue
                        if x["facing"] > 0:
                            answers[arm][x["street"]][x["kind"]] += 1
                        else:
                            k = (pt, x["street"])
                            bets[arm][k][1] += 1
                            bets[arm][k][0] += x["kind"] in ("bet", "raise")
                k = next(
                    (
                        j
                        for j, (x, y) in enumerate(zip(ra, rb, strict=False))
                        if (x["street"], x["seat"], x["kind"], x["to"])
                        != (y["street"], y["seat"], y["kind"], y["to"])
                    ),
                    None,
                )
                if k is None:
                    same += 1
                    continue
                x, y = ra[k], rb[k]
                who = "agent" if x["seat"] == me else "bot"
                key = f"{pt} | {x['street']} {situation(x)} | {who}: {label(x)} -> {label(y)}"
                row = rows[key]
                row[0] += 1
                row[1] += d
                ck = f"{x['street']} {'facing' if x['facing'] > 0 else 'unbet'} | {who}: {x['kind']} -> {y['kind']}"
                coarse[ck][0] += 1
                coarse[ck][1] += d
                if args.top:
                    longer = ha if len(ha["board"]) >= len(hb["board"]) else hb
                    agent_eq = (
                        equity(
                            ha["hole_cards"][str(me)],
                            ha["hole_cards"][str(bot)],
                            board_at(longer, x["street"]),
                        )
                        if x["street"] != "preflop"
                        else None
                    )
                    biggest.append(
                        {
                            "bb": round(d, 1),
                            "hand": f"{pa}#{i}",
                            "at": key,
                            "agent": "".join(ha["hole_cards"][str(me)]),
                            "bot": "".join(ha["hole_cards"][str(bot)]),
                            "board": "".join(longer["board"]),
                            "agent_equity_there": None if agent_eq is None else round(agent_eq, 3),
                            "A": line(ra, me, bb, ha["payoffs"][me]),
                            "B": line(rb, me, bb, hb["payoffs"][me]),
                        }
                    )
                if who == "agent" and x["facing"] > 0 and x["street"] != "preflop":
                    hand = ha["hole_cards"][str(me)]
                    vill = ha["hole_cards"][str(bot)]
                    longer = ha if len(ha["board"]) >= len(hb["board"]) else hb
                    e = equity(vill, hand, board_at(longer, x["street"]))
                    row[2].append(e)
                    row[3].append(e > 0.5)

        small = [0, 0.0, [], []]
        div = {}
        for key, (n, v, eq, ahead) in sorted(rows.items(), key=lambda kv: kv[1][1]):
            if n < args.min_hands:
                small[0] += n
                small[1] += v
                continue
            item = {"hands": n, "bb": round(v)}
            if eq:
                item["bot_equity"] = round(sum(eq) / len(eq), 3)
                item["bot_ahead"] = round(sum(ahead) / len(ahead), 3)
            div[key] = item
        div["(rows under --min-hands)"] = {"hands": small[0], "bb": round(small[1])}
        report[opp] = {
            "hands_same": same,
            "preflop_mismatch": preflop_mismatch,
            "by_pot_type": {
                pt: {
                    "hands": len(xs),
                    "bb": round(sum(xs)),
                    "bb_per_100": round(100 * sum(xs) / len(xs), 1),
                    "ci95": round(100 * ci(xs), 1),
                }
                for pt, xs in sorted(by_pot.items())
            },
            "first_difference_coarse": {
                k: {"hands": n, "bb": round(v)}
                for k, (n, v) in sorted(coarse.items(), key=lambda kv: kv[1][1])
            },
            "first_difference": div,
            "answers_to_bot_bets": {
                arm: {st: dict(v) for st, v in sorted(t.items(), key=lambda kv: STREETS.index(kv[0]))}
                for arm, t in answers.items()
            },
            "biggest": sorted(biggest, key=lambda r: -abs(r["bb"]))[: args.top],
            "agent_bet_share_when_unbet": {
                arm: {
                    f"{pt} {st}": f"{b_}/{n} = {b_ / max(n, 1):.0%}"
                    for (pt, st), (b_, n) in sorted(t.items())
                }
                for arm, t in bets.items()
            },
        }
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

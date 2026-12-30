"""Does the opponent play the river the way the read says?

For every river decision of a ``_v3`` bot, three things are put side by side: the read the agent had at that
hand (rebuilt from the public histories, as :class:`ReadTracker` does), where it came from (``own``: the
bot's river play in this role; ``borrowed``: his flop, turn and river play taken together, used while the river cell
has fewer than 20 chances), and the bot's real chances over the hands it could hold (:mod:`apai.eval.luck`).
Analysis after a match only (docs/phase12-low-variance-compare.md)::

    python scripts/diag_river_read.py --bots station_v3 human-bots/L3-s0 human-bots/L3-s10
    python scripts/diag_river_read.py --replays --bots station_v3 river/T3-s20 river/T3-s30

``--replays`` takes the decisions from the ``--river-replays`` files and also says at which decisions the
two arms part and what that costs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_less_luck import STYLES, load
from compare_rivers import load_rivers

SIZES = ((0.7, "up to 0.7 pot"), (1.1, "0.7-1.1 pot"), (2.0, "1.1-2 pot"), (math.inf, "over 2 pot"))
NAMES = ("fold", "passive", "aggressive")


def size_name(x: float) -> str:
    return next(name for edge, name in SIZES if x < edge)


def readings(hands: dict[int, dict]) -> dict[int, dict]:
    """index -> the read before that hand: river cell -> (source, shares)."""
    from apai.agents.offset_gto import ReadTracker, _merged
    from apai.eval.luck import replay

    first = hands[min(hands)]
    bot = next(p for p in first["players"] if p != "gto")
    tracker = ReadTracker(bot, refresh=200, first_read=50)  # the live settings
    out, version, now = {}, -1, {}
    for i in sorted(hands):
        if tracker.version != version:
            version, targets, now = tracker.version, tracker.targets(), {}
            for role in ("aggressor", "caller", "limped"):
                for sit in ("no_bet", "donk", "probe", "facing_bet", "facing_raise"):
                    t = targets("river", role, sit) if targets else None
                    if t is not None:
                        own = tracker._cells.get(("river", role, sit))
                        source = "own" if own is not None and own.n >= tracker.min_chances else "borrowed"
                        assert source == "own" or _merged("river", role, sit) in tracker._cells
                        now[role, sit] = (source, [float(x) for x in t])
        out[i] = now
        tracker.observe(replay(hands[i])[0])
    return out


def decisions(hand: dict, score, read: dict) -> list[dict]:
    """The bot's river decisions in ``hand``: situation, size faced, read and real shares."""
    from apai.eval.luck import replay
    from apai.features.roles import role_actions

    hist, _ = replay(hand)
    his = [a for a in role_actions(hist) if a.player != "gto"]
    out = []
    for a, real in zip(his, score.bot_shares, strict=True):
        if a.street == "river" and (a.role, a.situation) in read:
            source, shares = read[a.role, a.situation]
            if a.facing is not None and a.situation == "facing_bet":
                name = f"facing a bet, {size_name(a.facing)}"
            else:
                name = {"facing_raise": "facing a raise"}.get(a.situation, "may bet")
            out.append({"where": name, "source": source, "read": shares, "real": [float(x) for x in real]})
    return out


def act_name(hand: dict, k: int) -> str:
    pot = sum(a[3] for a in hand["actions"][:k])
    _, _, kind, amount, _, all_in = hand["actions"][k]
    if kind not in ("bet", "raise"):
        return kind
    return f"all-in {kind}" if all_in else f"{kind} {size_name(amount / pot).replace(' pot', '')}"


def strength(scorer, hand: dict, me: int) -> float:
    """Share of all hands that the agent's hand beats on this river (ties count half)."""
    from apai.eval.card_tables import combo

    board = hand["board"]
    win, tie = scorer._tables(tuple(board)).vs_random(board[3:])
    mine = combo(hand["hole_cards"][str(me)])
    return float(win[mine] + tie[mine] / 2)


def run(job: tuple) -> tuple[list[dict], list[dict]]:
    """(bot decisions, partings of the arms) of a chunk of hands. ``hands``: (hand by arm, read, weight)."""
    from apai.agents import make_agent
    from apai.eval.luck import DeckScorer

    name, hands = job
    bot, seen, parted = make_agent(name, name=name, seed=0), [], []
    scorer, deck = DeckScorer(), None
    for deck_now, index, arms, read, weight in hands:
        if deck_now != deck:
            scorer, deck = DeckScorer(), deck_now
        scores = {arm: scorer.score(h, bot) for arm, h in arms.items()}
        for arm, h in arms.items():
            seen += [{**d, "arm": arm, "w": weight} for d in decisions(h, scores[arm], read)]
        if len(arms) == 2 and arms["live"]["actions"] != arms["gto"]["actions"]:
            a, b = arms["live"], arms["gto"]
            pairs = enumerate(zip(a["actions"], b["actions"], strict=False))
            k = next(k for k, (x, y) in pairs if x != y)
            role = "limped"
            opens = [x for x in a["actions"][:k] if x[0] == "preflop" and x[2] == "raise"]
            me = a["players"].index("gto")
            if opens:
                role = "caller" if opens[-1][1] == me else "aggressor"  # the bot's role
            parted.append(
                {
                    "deck": deck_now,
                    "index": index,
                    "gto": act_name(b, k),
                    "live": act_name(a, k),
                    "source": read.get((role, "facing_bet"), ("none",))[0],
                    "diff": (scores["live"].fair - scores["gto"].fair) * weight,
                    "pot": sum(x[3] for x in a["actions"][:k]),
                    "beats": round(strength(scorer, a, me), 3),
                }
            )
    return seen, parted


def jams(r: dict) -> str:
    """Which arm puts in a jam (all-in or over 2 pots) that the other does not, and with how good a hand."""
    live, gto = ("all-in" in r[arm] or "over 2" in r[arm] for arm in ("live", "gto"))
    if live == gto:
        return "both or neither jam"
    hand = "under 80%" if r["beats"] < 0.8 else "80-90%" if r["beats"] < 0.9 else "over 90%"
    return f"only {'live' if live else 'gto'} jams, beats {hand} of hands"


def table(rows: list[dict]) -> list[dict]:
    """Average read and real shares per situation and source."""
    cells = defaultdict(list)
    for r in rows:
        cells[r["where"], r["source"]].append(r)
        cells[r["where"], "all"].append(r)
    out = []
    for (where, source), rs in sorted(cells.items()):
        w = sum(r["w"] for r in rs)
        avg = {
            k: [round(sum(r["w"] * r[k][i] for r in rs) / w, 3) for i in range(3)] for k in ("read", "real")
        }
        out.append({"where": where, "source": source, "decisions": round(w, 1), **avg})
    return out


def costs(rows: list[dict], decks: int, by) -> dict[str, dict]:
    """live minus gto in bb/100 over all hands, 95% interval over decks, per group."""
    groups = defaultdict(lambda: defaultdict(float))
    count = defaultdict(int)
    for r in rows:
        groups[by(r)][r["run"], r["deck"]] += r["diff"]
        count[by(r)] += 1
    unit, out = 100 / 2 / 2, {}
    for g, per_deck in groups.items():
        xs = list(per_deck.values())
        mean = sum(xs) / decks
        var = (sum(x * x for x in xs) - decks * mean**2) / (decks - 1)
        ci = 1.96 * math.sqrt(var / decks) * unit
        out[g] = {"n": count[g], "bb100": round(mean * unit, 2), "ci95": round(ci, 2)}
    return dict(sorted(out.items(), key=lambda x: x[1]["bb100"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="dir/tag of a run with the live settings")
    ap.add_argument("--bots", default=STYLES)
    ap.add_argument("--replays", action="store_true")
    ap.add_argument("--from-deck", type=int, default=25)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    report = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for bot in args.bots.split(","):
            seen, parted, decks = [], [], 0
            for run_ in args.runs:
                hands = load(Path(f"{run_}.{bot}.hands.jsonl"))
                read = readings(hands)
                decks += len(hands) // 2 - args.from_deck
                jobs = []
                if args.replays:
                    rivers = load_rivers(Path(f"{run_}.{bot}.rivers.jsonl"), hands)
                    for i in sorted(rivers):
                        for hands_by_arm in rivers[i].values():
                            arms = {arm: hands_by_arm[arm] for arm in ("live", "gto")}
                            jobs.append((i // 2, i, arms, read[i], 1 / len(rivers[i])))
                else:
                    for i in sorted(hands):
                        if any(a[0] == "river" for a in hands[i]["actions"]):
                            jobs.append((i // 2, i, {"live": hands[i]}, read[i], 1.0))
                jobs = [j for j in jobs if j[0] >= args.from_deck]
                chunks = [(bot, jobs[k : k + 60]) for k in range(0, len(jobs), 60)]
                for s, p in pool.map(run, chunks):
                    seen += s
                    parted += [{**x, "run": run_} for x in p]
            report[bot] = {"shares": table(seen)}
            if args.replays:
                report[bot] |= {"decks": decks, "partings": parted}
                report[bot]["costs"] = {
                    "all": costs(parted, decks, lambda r: "all"),
                    "gto -> live": costs(parted, decks, lambda r: f"{r['gto']} -> {r['live']}"),
                    "jams": costs(parted, decks, jams),
                    "read of his folds": costs(parted, decks, lambda r: r["source"]),
                }
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for bot, r in report.items():
        print(f"\n{bot}: [fold, passive, aggressive]")
        for x in r["shares"]:
            print(
                f"  {x['where']:30s} {x['source']:9s} {x['decisions']:7.1f}  read {x['read']}  real {x['real']}"
            )
        for cut, groups in r.get("costs", {}).items():
            print(f"  live - gto, bb/100, by {cut}")
            for g, v in groups.items():
                print(f"    {g:45s} {v['n']:5d} {v['bb100']:+7.2f} ±{v['ci95']:.2f}")


if __name__ == "__main__":
    main()

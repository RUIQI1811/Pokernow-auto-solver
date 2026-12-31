"""Paired comparison of heads-up runs against ``_v3`` bots, with most of the luck taken out.

Takes the same ``--save-hands`` files as ``compare_runs.py`` and scores every hand twice: the chips
won, and :mod:`apai.eval.luck`. Reports both, so the old number stays visible::

    python scripts/compare_less_luck.py --from-deck 25 --pairs L3-G3,R3-L3 --out less-luck.json \\
        --arm L3 s0=human-bots/L3-s0 s10=human-bots/L3-s10 \\
        --arm G3 s0=human-bots/G3-s0 s10=human-bots/G3-s10 \\
        --arm R3 s0=human-bots/R3-s0 s10=human-bots/R3-s10

``--pairs B-A`` is B minus A in bb/100. ``shift`` is the new score minus the old one over the hands of an
arm: it has to be 0 within its interval. Only the bots' heads-up program of this commit is known, so
the runs must have been played with the same ``human_v3.json`` numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from apai.eval.plans import PLANS, V3, Rule, verdict

STYLES = ",".join(V3)


def load(path: Path) -> dict[int, dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {
        h["index"]: h for h in map(json.loads, filter(str.strip, lines))
    }  # a repeated hand: the last counts


def score_deck(job: tuple[str, str, int, dict[str, list[dict]]]) -> dict[str, list[tuple[float, float]]]:
    """(won, without luck) of both hands of a deck, for every arm. ``job``: seed, bot, stack, hands by arm."""
    from apai.agents import make_agent
    from apai.eval.luck import DeckScorer

    _, name, stack, arms = job
    bot, scorer = make_agent(name, name=name, seed=0), DeckScorer()
    out: dict[str, list[tuple[float, float]]] = {arm: [] for arm in arms}
    for hands in zip(*arms.values(), strict=True):
        known: dict[str, tuple[float, float]] = {}  # arms that played the hand alike
        for arm, hand in zip(arms, hands, strict=True):
            key = json.dumps([hand["actions"], hand["board"]])
            if key not in known:
                s = scorer.score(hand, bot, stack=stack)
                known[key] = (s.won, s.fair)
            out[arm].append(known[key])
    return out


def stats(xs: list[float], unit: float) -> dict:
    """Mean and 95% interval; ``unit`` turns one entry into bb/100."""
    n, mean = len(xs), sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return {"mean": round(mean * unit, 1), "ci95": round(1.96 * math.sqrt(var / n) * unit, 1)}


def main() -> None:
    from apai.agents.human_like import styles_id
    from apai.eval.pairing import NotAPair, check_complete, check_settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", nargs="+", action="append", required=True, help="NAME seed=dir/tag ...")
    ap.add_argument("--pairs", required=True, help="B-A,... by arm name")
    ap.add_argument("--opponents", default=STYLES)
    ap.add_argument("--plan", choices=PLANS, default=None, help="take the adoption rule from this plan")
    ap.add_argument("--from-deck", type=int, default=25, help="reads start at hand 50")
    ap.add_argument("--to-deck", type=int, default=None, help="stop before this deck (a quick look)")
    ap.add_argument("--big-blind", type=int, default=2)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scores", type=Path, default=None, help="also write every hand's scores (JSON lines)")
    args = ap.parse_args()

    runs = {name: dict(r.split("=", 1) for r in rest) for name, *rest in args.arm}
    names, first = list(runs), next(iter(runs))
    pairs = [tuple(p.split("-")) for p in args.pairs.split(",")]
    settings = {}
    jobs = []
    try:
        for seed in runs[first]:
            for arm in names:
                settings[arm] = json.loads(Path(f"{runs[arm][seed]}.json").read_text(encoding="utf-8"))[
                    "settings"
                ]
                check_settings(settings[first], settings[arm], f"{first} and {arm}, {seed}")
                check_settings(
                    {"human_v3": styles_id()}, settings[arm], f"this commit's bots and {arm}, {seed}"
                )
            for bot in args.opponents.split(","):
                hands = {arm: load(Path(f"{runs[arm][seed]}.{bot}.hands.jsonl")) for arm in names}
                base = hands[first]
                for arm in names[1:]:
                    other = hands[arm]
                    common = base.keys() & other.keys()
                    check_complete(len(base), len(other), len(common), f"{seed} {bot}, {arm}", False)
                    if any(base[i]["hole_cards"] != other[i]["hole_cards"] for i in common):
                        raise NotAPair(f"{seed} {bot}: {first} and {arm} have different cards")
                end = min(len(base) // 2, args.to_deck or len(base))
                stack = settings[first]["stack"]
                for d in range(args.from_deck, end):
                    both = (2 * d, 2 * d + 1)
                    jobs.append((seed, bot, stack, {arm: [hands[arm][i] for i in both] for arm in names}))
    except NotAPair as e:
        raise SystemExit(str(e)) from None

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        scored = list(pool.map(score_deck, jobs, chunksize=8))

    if args.scores:
        rows = [
            {
                "seed": j[0],
                "bot": j[1],
                "index": hand["index"],
                "arm": arm,
                "won": w,
                "less_luck": round(f, 3),
            }
            for j, s in zip(jobs, scored, strict=True)
            for arm in names
            for hand, (w, f) in zip(j[3][arm], s[arm], strict=True)
        ]
        args.scores.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    per_deck, per_hand = 100 / args.big_blind / 2, 100 / args.big_blind
    report: dict = {"decks": len(jobs), "arms": {}, "pairs": {}, "decisions": {}}
    for arm in names:
        hands = [h for s in scored for h in s[arm]]
        report["arms"][arm] = {
            "won": stats([w for w, _ in hands], per_hand),
            "less_luck": stats([f for _, f in hands], per_hand),
            "shift": stats([f - w for w, f in hands], per_hand),
        }
    for b, a in pairs:
        rows = [
            (j[0], j[1], *(sum(x[k] - y[k] for x, y in zip(s[b], s[a], strict=True)) for k in (0, 1)))
            for j, s in zip(jobs, scored, strict=True)
        ]
        groups = {"pooled": rows}
        groups |= {seed: [r for r in rows if r[0] == seed] for seed in runs[first]}
        groups |= {bot: [r for r in rows if r[1] == bot] for bot in args.opponents.split(",")}
        report["pairs"][f"{b}-{a}"] = {
            g: {"won": stats([r[2] for r in rs], per_deck), "less_luck": stats([r[3] for r in rs], per_deck)}
            for g, rs in groups.items()
        }
        pooled = report["pairs"][f"{b}-{a}"]["pooled"]["less_luck"]
        rule = PLANS[args.plan].rule if args.plan else Rule.NOT_WORSE
        decides = args.to_deck is None
        report["decisions"][f"{b}-{a}"] = (
            verdict(pooled["mean"], pooled["ci95"], rule) if decides else "none: an early look"
        )
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

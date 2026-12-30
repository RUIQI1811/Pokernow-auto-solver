"""Which arm plays the river best? Scores the files of ``gto_vs_bots.py --river-replays``.

Every hand that reached the river with a read was finished on several river cards by every arm, from the
same turn. For a pair ``B-A`` a hand counts B minus A, averaged over its cards; a hand without replays counts
0, because all arms play it alike. The result is in bb/100 over all hands of the match, scored with
:mod:`apai.eval.luck`; the interval is over decks::

    python scripts/compare_rivers.py --from-deck 25 --out rivers.json s20=river/T3-s20 s30=river/T3-s30
    python scripts/compare_rivers.py --from-deck 25 --pairs guard-live,guard-gto s40=... s43=...

Runs may have been played against different bots; each is counted for its own (or for ``--opponents``).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_less_luck import STYLES, load, stats


def before_river(hand: dict) -> list:
    return [hand["board"][:4], *(a for a in hand["actions"] if a[0] != "river")]


def load_rivers(
    path: Path, played: dict[int, dict], arms: tuple[str, ...] = ("live", "gto")
) -> dict[int, dict[str, dict[str, dict]]]:
    """index -> card -> arm -> hand. A resumed match writes some hands twice: the last counts, and only
    if it starts from the turn that the match kept."""
    out: dict[int, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for line in filter(str.strip, path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row["index"] in played and before_river(row) == before_river(played[row["index"]]):
            out[row["index"]][row["card"]][row["arm"]] = row
    for index, cards in out.items():
        if any(not set(arms) <= set(hands) for hands in cards.values()):
            raise SystemExit(f"{path.name}: hand {index} lacks an arm; is the run unfinished?")
    return out


def score_deck(job: tuple[str, int, list[tuple[str, str]], list[dict[str, dict[str, dict]]]]) -> list[dict]:
    """Per pair (B, A), B minus A summed over both hands of the deck: chips won, and without luck."""
    from apai.agents import make_agent
    from apai.eval.luck import DeckScorer

    name, stack, pairs, hands = job
    bot, scorer = make_agent(name, name=name, seed=0), DeckScorer()
    out = [{"won": 0.0, "fair": 0.0, "rivers": 0, "differ": 0, "hands": len(hands)} for _ in pairs]
    for cards in hands:
        for arms in cards.values():
            known: dict[str, tuple[float, float]] = {}  # arms that played the river alike

            def score(hand: dict, known=known) -> tuple[float, float]:
                key = json.dumps(hand["actions"])
                if key not in known:
                    s = scorer.score(hand, bot, stack=stack)
                    known[key] = (s.won, s.fair)
                return known[key]

            for r, (b, a) in zip(out, pairs, strict=True):
                r["rivers"] += 1
                if arms[a]["actions"] == arms[b]["actions"]:
                    continue
                r["differ"] += 1
                (won_a, fair_a), (won_b, fair_b) = score(arms[a]), score(arms[b])
                r["won"] += (won_b - won_a) / len(cards)
                r["fair"] += (fair_b - fair_a) / len(cards)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="seed=dir/tag ...")
    ap.add_argument("--opponents", default=STYLES)
    ap.add_argument("--pairs", default="gto-live", help="B-A,... by arm name")
    ap.add_argument("--from-deck", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pairs = [tuple(p.split("-")) for p in args.pairs.split(",")]
    arms = tuple(dict.fromkeys(a for p in pairs for a in p))
    jobs, keys = [], []
    for seed, run in (r.split("=", 1) for r in args.runs):
        settings = json.loads(Path(f"{run}.json").read_text(encoding="utf-8"))["settings"]
        its_own = settings.get("opponents", args.opponents).split(",")
        for bot in (b for b in args.opponents.split(",") if b in its_own):
            played = load(Path(f"{run}.{bot}.hands.jsonl"))
            if len(played) != 2 * settings["decks"]:
                raise SystemExit(f"{seed} {bot}: {len(played)} hands of {2 * settings['decks']}, unfinished")
            rivers = load_rivers(Path(f"{run}.{bot}.rivers.jsonl"), played, arms)
            for d in range(args.from_deck, settings["decks"]):
                jobs.append(
                    (bot, settings["stack"], pairs, [rivers[i] for i in (2 * d, 2 * d + 1) if i in rivers])
                )
                keys.append((seed, bot))

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_deck, jobs, chunksize=8))

    per_deck = 100 / 2 / 2  # chips per deck to bb/100: 2 chips a blind, 2 hands a deck
    report: dict = {"decks": len(jobs)}
    for n, (b, a) in enumerate(pairs):
        mine = [r[n] for r in rows]
        groups = {"pooled": mine}
        for i in (0, 1):
            for g in dict.fromkeys(k[i] for k in keys):
                groups[g] = [r for k, r in zip(keys, mine, strict=True) if k[i] == g]
        report[f"{b}-{a}"] = {
            g: {
                "won": stats([r["won"] for r in rs], per_deck),
                "less_luck": stats([r["fair"] for r in rs], per_deck),
                **{k: sum(r[k] for r in rs) for k in ("hands", "rivers", "differ")},
            }
            for g, rs in groups.items()
        }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

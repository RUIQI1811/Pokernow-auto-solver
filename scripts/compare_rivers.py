"""Is the river better with or without the read? Scores the files of ``gto_vs_bots.py --river-replays``.

Every hand that reached the river with a read was finished on several river cards by both arms, from the
same turn. A hand counts ``gto`` minus ``live``, averaged over its cards; a hand without replays counts 0,
because both arms play it alike. The result is in bb/100 over all hands of the match, scored with
:mod:`apai.eval.luck`; the interval is over decks::

    python scripts/compare_rivers.py --from-deck 25 --out rivers.json s20=river/T3-s20 s30=river/T3-s30
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_less_luck import STYLES, load, stats

ARMS = ("live", "gto")


def before_river(hand: dict) -> list:
    return [hand["board"][:4], *(a for a in hand["actions"] if a[0] != "river")]


def load_rivers(path: Path, played: dict[int, dict]) -> dict[int, dict[str, dict[str, dict]]]:
    """index -> card -> arm -> hand. A resumed match writes some hands twice: the last counts, and only
    if it starts from the turn that the match kept."""
    out: dict[int, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for line in filter(str.strip, path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row["index"] in played and before_river(row) == before_river(played[row["index"]]):
            out[row["index"]][row["card"]][row["arm"]] = row
    for index, cards in out.items():
        if any(set(arms) != set(ARMS) for arms in cards.values()):
            raise SystemExit(f"{path.name}: hand {index} lacks an arm; is the run unfinished?")
    return out


def score_deck(job: tuple[str, int, list[dict[str, dict[str, dict]]]]) -> dict:
    """gto minus live, summed over both hands of the deck: chips won, and without luck."""
    from apai.agents import make_agent
    from apai.eval.luck import DeckScorer

    name, stack, hands = job
    bot, scorer = make_agent(name, name=name, seed=0), DeckScorer()
    won = fair = 0.0
    n = differ = 0
    for cards in hands:
        for arms in cards.values():
            n += 1
            live, gto = arms["live"], arms["gto"]
            if live["actions"] == gto["actions"]:
                continue
            differ += 1
            a, b = (scorer.score(h, bot, stack=stack) for h in (live, gto))
            won += (b.won - a.won) / len(cards)
            fair += (b.fair - a.fair) / len(cards)
    return {"won": won, "fair": fair, "rivers": n, "differ": differ, "hands": len(hands)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="seed=dir/tag ...")
    ap.add_argument("--opponents", default=STYLES)
    ap.add_argument("--from-deck", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    jobs, keys = [], []
    for seed, run in (r.split("=", 1) for r in args.runs):
        settings = json.loads(Path(f"{run}.json").read_text(encoding="utf-8"))["settings"]
        for bot in args.opponents.split(","):
            played = load(Path(f"{run}.{bot}.hands.jsonl"))
            if len(played) != 2 * settings["decks"]:
                raise SystemExit(f"{seed} {bot}: {len(played)} hands of {2 * settings['decks']}, unfinished")
            rivers = load_rivers(Path(f"{run}.{bot}.rivers.jsonl"), played)
            for d in range(args.from_deck, settings["decks"]):
                jobs.append((bot, settings["stack"], [rivers[i] for i in (2 * d, 2 * d + 1) if i in rivers]))
                keys.append((seed, bot))

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_deck, jobs, chunksize=8))

    groups = {"pooled": rows}
    for i in (0, 1):
        for g in dict.fromkeys(k[i] for k in keys):
            groups[g] = [r for k, r in zip(keys, rows, strict=True) if k[i] == g]
    per_deck = 100 / 2 / 2  # chips per deck to bb/100: 2 chips a blind, 2 hands a deck
    report = {
        g: {
            "won": stats([r["won"] for r in rs], per_deck),
            "less_luck": stats([r["fair"] for r in rs], per_deck),
            **{k: sum(r[k] for r in rs) for k in ("hands", "rivers", "differ")},
        }
        for g, rs in groups.items()
    }
    text = json.dumps({"decks": len(jobs), "gto-live": report}, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

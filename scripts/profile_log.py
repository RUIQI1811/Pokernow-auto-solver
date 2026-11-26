"""Four-block profile of every player in a PokerNow log (exported with the official button).

Blocks: preflop (open / limp / fold, vs limp, vs open, vs 3-bet); postflop as the preflop
aggressor (last preflop raiser); postflop as a preflop caller; limped pots (nobody raised). Each cell: chances, estimated fold / passive /
aggressive shares with 95% intervals, and the median bet size as a share of the pot.

The estimate shrinks toward a flat prior (or ``--population``, a JSON file written by
``--save-population`` from simulated play) with strength ``--strength`` pseudo-chances.

Only public information is used: the exporter's own hole cards and unshown cards are dropped
by the importer. Output goes to the terminal; nothing is written into the repository.

  python scripts/profile_log.py path/to/poker_now_log.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from apai.data import load_pokernow_log
from apai.features.roles import role_table
from apai.modeling.role_profile import BLOCKS, profile

SITUATIONS = {
    "open": "首个入池",
    "vs_limp": "面对溜入",
    "bb_option": "大盲面对溜入",
    "vs_open": "面对加注",
    "vs_3bet": "面对 3bet",
    "no_bet": "没人下注",
    "donk": "先于对方行动",
    "probe": "对方过牌后",
    "facing_bet": "面对下注",
    "facing_raise": "面对加注",
}
STREETS = {"preflop": "翻前", "postflop": "翻后合计", "flop": "翻牌", "turn": "转牌", "river": "河牌"}
ORDER = list(STREETS)


def _pct(p, iv):
    return f"{p * 100:3.0f}% [{iv[0] * 100:.0f}-{iv[1] * 100:.0f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--strength", type=float, default=5.0)
    ap.add_argument("--streets", action="store_true", help="also show flop / turn / river separately")
    args = ap.parse_args()

    rep = load_pokernow_log(args.log)
    print(f"{len(rep.hands)} hands imported, skipped: {dict(rep.skipped) or 'none'}")
    tables = role_table(rep.hands)
    for player in sorted(tables):
        print(f"\n=== {player}")
        prof = profile(tables[player], strength=args.strength)
        for block, title in BLOCKS.items():
            cells = prof[block]
            keys = sorted(cells, key=lambda k: (ORDER.index(k[0]), list(SITUATIONS).index(k[1])))
            keys = [k for k in keys if k[0] in ("preflop", "postflop") or args.streets]
            if not keys:
                continue
            print(f"  -- {title}")
            print(f"     {'':18s}{'次数':>5s}   {'弃牌':14s}  {'过牌/跟注':14s}  {'下注/加注':14s}  注码")
            for k in keys:
                c = cells[k]
                fold = (
                    _pct(c.probs[0], c.intervals[0])
                    if k[1] not in ("no_bet", "donk", "probe", "bb_option")
                    else "-"
                )
                size = f"{c.size:.2f}" if c.size is not None else "-"
                label = f"{STREETS[k[0]]} {SITUATIONS[k[1]]}"
                print(
                    f"     {label:18s}{c.n:5d}   {fold:14s}  {_pct(c.probs[1], c.intervals[1]):14s}"
                    f"  {_pct(c.probs[2], c.intervals[2]):14s}  {size}"
                )


if __name__ == "__main__":
    main()

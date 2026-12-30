"""Why the size-read arm lost: read coverage per size, and where the chips moved.

Reads two ``--save-hands`` runs of the same deals (A = baseline, B = size reads), per
opponent, and reports:

* ``coverage``: in B's read of the bot (``role_table(by_size=True)``), every postflop
  cell facing a bet, with its chances after 200, 600 and 1000 hands, and those of the
  all-streets cell it falls back to; ``read`` says whether either reaches ``--min-chances``
  by hand 1000 (otherwise the solve keeps that node at GTO).
* ``agent_bets``: the agent's postflop bets/raises per street and size bucket (chips added
  over the pot, as in the reads), in A and in B: count and chips won in those hands.
* ``moved``: the paired B − A chips, split by (A's, B's) biggest postflop bet bucket in the
  hand, largest first.

    python scripts/diag_size_reads.py <dir>/TM-T-s0 <dir>/SZ-s0 --from-deck 25
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from apai.core.types import ActionKind, ActionRecord, HandHistory, Street
from apai.features.decisions import AGGRESSIVE
from apai.features.roles import role_actions, role_table, size_bucket

OPPONENTS = ("nit", "tag", "lag", "station", "maniac", "passive")


def load(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            out[h["index"]] = h
    return out


def history(h: dict, stack: int) -> HandHistory:
    return HandHistory(
        hand_id=str(h["index"]),
        table_id="diag",
        deck_seed=None,
        players=list(h["players"]),
        button=h["button"],
        small_blind=1,
        big_blind=2,
        starting_stacks=[stack] * len(h["players"]),
        hole_cards={int(k): tuple(v) for k, v in h["hole_cards"].items()},
        board=list(h["board"]),
        actions=[
            ActionRecord(Street(s), seat, ActionKind(k), amount, to, bool(ai))
            for s, seat, k, amount, to, ai in h["actions"]
        ],
        shown={int(k): tuple(v) for k, v in h.get("shown", {}).items()},
        payoffs=list(h["payoffs"]),
    )


def me(h: dict) -> int:
    return h["players"].index("gto")


def agent_bets(hist: HandHistory) -> list[tuple[str, str]]:
    return [
        (r.street, size_bucket(r.size))
        for r in role_actions(hist)
        if r.player == "gto" and r.street != "preflop" and r.label == AGGRESSIVE and r.size is not None
    ]


def biggest(bets: list[tuple[str, str]]) -> str:
    order = ("none", "50", "75", "100", "allin")
    return max((b for _, b in bets), key=order.index, default="none")


def merged(cell: tuple[str, str, str]) -> tuple[str, str, str]:
    base, _, size = cell[2].partition("@")
    base = "facing_bet" if base.startswith("facing") else base
    return ("postflop", cell[1], f"{base}@{size}" if size else base)


def coverage(hists: list[HandHistory], bot: str, min_chances: int) -> list[dict]:
    snaps = {}
    for k in (200, 600, 1000):
        cells = role_table(hists[:k], by_size=True).get(bot, {})
        table: dict[tuple, int] = defaultdict(int)
        for cell, c in cells.items():
            if cell[0] == "preflop" or "@" not in cell[2]:
                continue
            table[cell] += c.n
            table[merged(cell)] += c.n
        snaps[k] = table
    rows = {}
    for cell in sorted(c for c in snaps[1000] if c[0] != "postflop"):
        m = merged(cell)
        n = "/".join(str(snaps[k].get(cell, 0)) for k in (200, 600, 1000))
        mn = "/".join(str(snaps[k].get(m, 0)) for k in (200, 600, 1000))
        ok = max(snaps[1000].get(cell, 0), snaps[1000].get(m, 0)) >= min_chances
        rows["/".join(cell)] = f"n {n} | merged {mn} | {'read' if ok else 'GTO'}"
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline run, dir/tag")
    ap.add_argument("b", help="size-read run, dir/tag")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--from-deck", type=int, default=25)
    ap.add_argument("--min-chances", type=int, default=20)
    ap.add_argument("--stack", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report = {}
    for opp in args.opponents.split(","):
        a = load(Path(f"{args.a}.{opp}.hands.jsonl"))
        b = load(Path(f"{args.b}.{opp}.hands.jsonl"))
        bot = next(p for p in next(iter(b.values()))["players"] if p != "gto")
        hb = [history(b[i], args.stack) for i in sorted(b)]
        bets = {"A": defaultdict(lambda: [0, 0.0]), "B": defaultdict(lambda: [0, 0.0])}
        moved: dict[str, list] = defaultdict(lambda: [0, 0.0])
        for i in sorted(a.keys() & b.keys()):
            if i // 2 < args.from_deck:
                continue
            ha, hb_ = history(a[i], args.stack), history(b[i], args.stack)
            pa, pb = a[i]["payoffs"][me(a[i])], b[i]["payoffs"][me(b[i])]
            ba, bb_ = agent_bets(ha), agent_bets(hb_)
            for arm, bs, p in (("A", ba, pa), ("B", bb_, pb)):
                for key in set(bs):
                    bets[arm]["/".join(key)][0] += 1
                    bets[arm]["/".join(key)][1] += p / 2
            key = f"{biggest(ba)} -> {biggest(bb_)}"
            moved[key][0] += 1
            moved[key][1] += (pb - pa) / 2
        report[opp] = {
            "coverage (chances at 200/600/1000 hands)": coverage(hb, bot, args.min_chances),
            "agent_bets": {
                k: f"A {bets['A'][k][0]} hands {round(bets['A'][k][1])} bb | B {bets['B'][k][0]} hands {round(bets['B'][k][1])} bb"
                for k in sorted(set(bets["A"]) | set(bets["B"]))
            },
            "moved_bb": {
                k: f"{n} hands {round(v)} bb"
                for k, (n, v) in sorted(moved.items(), key=lambda kv: abs(kv[1][1]), reverse=True)
            },
        }
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

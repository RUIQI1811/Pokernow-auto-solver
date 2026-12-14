"""Where a tree change lost chips: paired B − A per opponent, split by how the hand went.

Reads two ``--save-hands`` runs of the same deals (A = baseline, B = new tree) and splits
the paired B − A chips (in bb) by:

* ``by_street``: the last street B's hand reached (preflop, flop, turn, river).
* ``by_end``: how B's hand ended (agent folded, bot folded, showdown), with A's end next
  to it, e.g. ``showdown -> agent_fold``.
* ``agent_folds``: for A and B, how often the agent folded on each street and to what,
  with the chips lost in those hands.

    python scripts/diag_tree_loss.py <dir>/TM-T-s0 <dir>/MA-s0 --from-deck 0
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

OPPONENTS = ("nit", "tag", "lag", "station", "maniac", "passive")
STREETS = ("preflop", "flop", "turn", "river")


def load(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h = json.loads(line)
            out[h["index"]] = h
    return out


def last_street(h: dict) -> str:
    return max((a[0] for a in h["actions"]), key=lambda s: STREETS.index(s) if s in STREETS else -1)


def end(h: dict) -> tuple[str, str]:
    me = h["players"].index("gto")
    folds = [a for a in h["actions"] if a[2] == "fold"]
    if not folds:
        return "showdown", ""
    who = "agent_fold" if folds[-1][1] == me else "bot_fold"
    return who, folds[-1][0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline run, dir/tag")
    ap.add_argument("b", help="new run, dir/tag")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--from-deck", type=int, default=0)
    ap.add_argument("--big-blind", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    bb = args.big_blind
    report: dict[str, dict] = {}
    total: dict[str, dict] = {"by_street": defaultdict(float), "by_end": defaultdict(float)}
    for opp in args.opponents.split(","):
        a = load(Path(f"{args.a}.{opp}.hands.jsonl"))
        b = load(Path(f"{args.b}.{opp}.hands.jsonl"))
        by_street: dict[str, list] = defaultdict(lambda: [0, 0.0])
        by_end: dict[str, list] = defaultdict(lambda: [0, 0.0])
        folds = {"A": defaultdict(lambda: [0, 0.0]), "B": defaultdict(lambda: [0, 0.0])}
        for i in sorted(a.keys() & b.keys()):
            if i // 2 < args.from_deck:
                continue
            pa = a[i]["payoffs"][a[i]["players"].index("gto")] / bb
            pb = b[i]["payoffs"][b[i]["players"].index("gto")] / bb
            d = pb - pa
            s = last_street(b[i])
            by_street[s][0] += 1
            by_street[s][1] += d
            ea, eb = end(a[i]), end(b[i])
            key = f"{ea[0]} -> {eb[0]}"
            by_end[key][0] += 1
            by_end[key][1] += d
            total["by_street"][s] += d
            total["by_end"][key] += d
            for arm, (who, st), p in (("A", ea, pa), ("B", eb, pb)):
                if who == "agent_fold":
                    folds[arm][st][0] += 1
                    folds[arm][st][1] += p

        def fmt(t: dict) -> dict:
            return {k: f"{n} hands, {v:+.0f} bb" for k, (n, v) in sorted(t.items(), key=lambda kv: kv[1][1])}

        report[opp] = {
            "by_street": fmt(by_street),
            "by_end (A -> B)": fmt(by_end),
            "agent_folds": {arm: fmt(t) for arm, t in folds.items()},
        }
    report["all"] = {
        k: {kk: f"{vv:+.0f} bb" for kk, vv in sorted(v.items(), key=lambda kv: kv[1])}
        for k, v in total.items()
    }
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

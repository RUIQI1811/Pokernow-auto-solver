"""How well did the read predict the opponent, decision by decision, in finished matches?

Replays ``--save-hands`` files through :class:`~apai.agents.offset_gto.ReadTracker`, exactly as
the agent saw them (public view only, same refresh points), and compares the read in force at
each postflop bet or raise the opponent faced with what he then did. Four reads side by side:
the plain one (live), the fold curve, and each with ``raise_reads``. Reported per situation and
all-in or not: real and predicted fold / raise shares, and the log loss of the prediction
(lower is better), over the decisions where every read has an opinion.

    python scripts/diag_read_accuracy.py fold-curve/LV-s0 fold-curve/FV-s0 --opponents nit_v2,tag_v2
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from apai.agents.offset_gto import ReadTracker
from apai.core.types import ActionKind, ActionRecord, HandHistory, Street
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.features.roles import role_actions

READS = {
    "plain": {},
    "plain+raise": {"raise_reads": True},
    "curve": {"fold_curve": True},
    "curve+raise": {"fold_curve": True, "raise_reads": True},
}


def history(d: dict) -> HandHistory:
    return HandHistory(
        hand_id=str(d["index"]),
        table_id="t",
        deck_seed=None,
        players=d["players"],
        button=d["button"],
        small_blind=1,
        big_blind=2,
        starting_stacks=[],
        hole_cards={},
        board=d["board"],
        actions=[
            ActionRecord(Street(st), seat, ActionKind(kind), amount, to, all_in)
            for st, seat, kind, amount, to, all_in in d["actions"]
        ],
    )


def replay(path: Path, opponent: str) -> dict[tuple, list]:
    """(situation, facing an all-in) -> [(what he did, prediction per read)]."""
    hands = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        h = json.loads(line)
        hands[h["index"]] = h  # on a resumed run the last line of a hand counts
    trackers = {k: ReadTracker(opponent, refresh=200, first_read=50, **kw) for k, kw in READS.items()}
    out = defaultdict(list)
    for i in sorted(hands):
        h = history(hands[i])
        voluntary = [a for a in h.actions if a.kind not in (ActionKind.POST_SB, ActionKind.POST_BB)]
        reads = {k: t.sized_targets() if t.fold_curve else t.targets() for k, t in trackers.items()}
        for j, r in enumerate(role_actions(h)):
            if reads["plain"] is None or r.player != opponent or r.facing is None:
                continue
            all_in = voluntary[j - 1].all_in
            row = []
            for k, t in trackers.items():
                cell = (r.street, r.role, r.situation) + ((r.facing,) if t.fold_curve else ())
                p = reads[k](*cell)
                if p is None:
                    break
                p = np.array(p, float)
                if all_in:  # as locking.range_freqs does where he cannot raise
                    p[PASSIVE] += p[AGGRESSIVE] if t.raise_reads else 0.0
                    p[AGGRESSIVE] = 0.0
                row.append(p / p.sum())
            else:
                out[(r.situation, all_in)].append((r.label, row))
        for t in trackers.values():
            t.observe(h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="dir/tag of each run")
    ap.add_argument("--opponents", required=True)
    args = ap.parse_args()
    total = defaultdict(list)
    for run in args.runs:
        for o in args.opponents.split(","):
            for key, rows in replay(Path(f"{run}.{o}.hands.jsonl"), o).items():
                total[key] += rows
    for (situation, all_in), rows in sorted(total.items()):
        did = np.array([x for x, _ in rows])
        pred = np.array([p for _, p in rows])  # decision, read, [fold, passive, aggressive]
        print(
            f"{situation}{' (all-in)' if all_in else ''}: {len(rows)} decisions, "
            f"real fold {np.mean(did == FOLD):.3f} raise {np.mean(did == AGGRESSIVE):.3f}"
        )
        for i, name in enumerate(READS):
            loss = -np.log(np.maximum(pred[np.arange(len(did)), i, did], 1e-3)).mean()
            print(
                f"  {name:12s} fold {pred[:, i, FOLD].mean():.3f} "
                f"raise {pred[:, i, AGGRESSIVE].mean():.3f}  log loss {loss:.3f}"
            )


if __name__ == "__main__":
    main()

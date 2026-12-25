"""Merge gto_vs_bots.py result files (e.g. CI shards) into one summary per opponent.

python scripts/merge_runs.py results/*.json --out experiments/<run>/summary.json --markdown summary.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from apai.eval import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--big-blind", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--markdown", type=Path, default=None)
    args = ap.parse_args()

    chips: dict[str, list[int]] = defaultdict(list)
    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    settings = []
    for f in args.files:
        data = json.loads(f.read_text(encoding="utf-8"))
        settings.append(data["settings"])
        for m in data["matches"]:
            chips[m["opponent"]] += m["gto_chips_per_hand"]
            for k, v in m["agent_stats"].items():
                stats[m["opponent"]][k] += v

    rows = []
    for opp in sorted(chips):
        s = summarize(chips[opp], args.big_blind, block_size=2).to_dict()
        st = stats[opp]
        rows.append(
            {
                "opponent": opp,
                "gto": s,
                "fallback_share": round(st.get("fallback", 0) / max(st.get("decisions", 1), 1), 4),
                "agent_stats": {k: round(v, 2) for k, v in st.items()},
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"inputs": [str(f) for f in args.files], "settings": settings, "summary": rows}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "| 对手 | 手数 | GTO bb/100 | 95% 置信区间 | 兜底比例 |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for r in rows:
        g = r["gto"]
        lo, hi = g["ci_low"], g["ci_high"]
        lines.append(
            f"| {r['opponent']} | {g['hands']} | {g['bb_per_100']:+.1f} | [{lo:.1f}, {hi:.1f}] | {r['fallback_share']:.1%} |"
        )
    table = "\n".join(lines)
    print(table)
    if args.markdown:
        args.markdown.write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

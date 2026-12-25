"""Benchmark flop solves (heads-up, 1/2 blinds, from the solved preflop ranges).

Run on the machine that will build the flop library, with a GPU build of
GTOpen (scripts/build_gtopen.sh), to size the library before building it.

  python scripts/bench_flop.py --out bench_flop.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

from apai.solvers.gtopen import PINNED_COMMIT, GTOpenServer, PostflopSpot, PreflopGame, StreetSizes
from apai.solvers.postflop import FLOP_TREE, TreeShape
from apai.solvers.preflop import PreflopSolution

RICH_TREE = TreeShape(
    sizes=[StreetSizes([33, 75], [100]), StreetSizes([66], []), StreetSizes([75], [])],
    max_raises=2,
    add_allin=True,
)
LINES = {"srp": (2, 1), "limped": (1, 0), "3bet": (2, 2, 1)}  # HU preflop tree paths
FLOPS = ["Qs7h2d", "Th9h8c", "AsKd5s"]


def gpu_info() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi not found"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--target", type=float, default=0.5, help="target exploitability, percent of pot")
    ap.add_argument("--lines", default="srp,3bet,limped")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("bench_flop.json"))
    args = ap.parse_args()

    report = {
        "gtopen_commit": PINNED_COMMIT,
        "machine": platform.platform(),
        "processor": platform.processor(),
        "gpu": gpu_info(),
        "rows": [],
    }
    bb = 2
    with GTOpenServer(threads=args.threads) as client:
        report["gtopen_version"] = client.version()
        pf = PreflopSolution.solve(client, PreflopGame.heads_up(args.stack_bb))
        for line in args.lines.split(","):
            ex = pf.node(LINES[line]).export
            for tree_name, shape in (("small", FLOP_TREE), ("rich", RICH_TREE)):
                for flop in FLOPS:
                    spot = PostflopSpot(
                        flop,
                        ex["range_oop"],
                        ex["range_ip"],
                        ex["pot_bb"] * bb,
                        ex["eff_stack_bb"] * bb,
                        oop=shape.sizes,
                        ip=shape.sizes,
                        max_raises=shape.max_raises,
                        add_allin=shape.add_allin,
                    )
                    built = client.build_spot(spot)
                    t = time.monotonic()
                    st = client.solve(max_iterations=args.iterations, target_exploit_pct=args.target)
                    row = {
                        "line": line,
                        "tree": tree_name,
                        "flop": flop,
                        "nodes": built.get("nodes"),
                        "arena_mb": built.get("arena_mb"),
                        "vram_mb": built.get("vram_mb"),
                        "gpu_available": built.get("gpu_available"),
                        "solved_on_gpu": st.get("gpu"),
                        "gpu_note": st.get("gpu_note"),
                        "iterations": st.get("iteration"),
                        "exploit_pct": st.get("exploit_pct"),
                        "seconds": round(time.monotonic() - t, 1),
                    }
                    report["rows"].append(row)
                    print(json.dumps(row), flush=True)
                    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

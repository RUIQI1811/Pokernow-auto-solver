"""Build the flop library (see src/apai/solvers/flop_library.py).

Solves every canonical flop for the chosen preflop lines and stack depths and
writes one file per flop. Files that already exist are skipped, so the build
can be stopped and resumed, or split across machines with --shard/--num-shards.

  python scripts/build_flop_library.py --out flop_library --stacks 100 --lines 2-1 \
      --iterations 1000 --target 0.5

Preflop lines are paths in GTOpen's heads-up preflop tree, e.g. 2-1 = SB
raises, BB calls; 1-0 = SB limps, BB checks; 2-2-1 = SB raises, BB 3-bets,
SB calls. Run with --list-lines to see them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from apai.solvers.flop_library import FlopLibrary, all_canonical_flops, build_entry
from apai.solvers.gtopen import PINNED_COMMIT, GTOpenServer, PostflopSpot, PreflopGame
from apai.solvers.postflop import TREES
from apai.solvers.preflop import PreflopSolution

BIG_BLIND = 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("flop_library"))
    ap.add_argument("--stacks", default="100", help="comma-separated effective stacks in bb")
    ap.add_argument("--lines", default="2-1", help="comma-separated preflop tree paths")
    ap.add_argument(
        "--tree",
        choices=sorted(TREES),
        default="default",
        help="bet sizes (postflop.TREES); build each into its own --out folder",
    )
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--target", type=float, default=0.5, help="target exploitability, percent of pot")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new flops")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--list-lines", action="store_true")
    args = ap.parse_args()

    flop_tree = TREES[args.tree][0]
    lib = FlopLibrary(args.out)
    flops = [f for i, f in enumerate(all_canonical_flops()) if i % args.num_shards == args.shard]
    done = 0
    with GTOpenServer(threads=args.threads) as client:
        for stack in (float(s) for s in args.stacks.split(",")):
            game = PreflopGame.heads_up(stack)
            pf = PreflopSolution.solve(client, game)
            if args.list_lines:
                for path, node in sorted(pf.nodes.items()):
                    if node.export and node.export["eff_stack_bb"] > 0:
                        print(
                            f"{stack:g}bb",
                            "-".join(map(str, path)),
                            node.export["pot_type"],
                            node.export["pot_bb"],
                        )
                continue
            for line in args.lines.split(","):
                path = tuple(int(x) for x in line.split("-"))
                ex = pf.node(path).export
                pot, eff = ex["pot_bb"] * BIG_BLIND, ex["eff_stack_bb"] * BIG_BLIND
                for flop in flops:
                    out = lib.path(line, stack, flop)
                    if out.exists():
                        continue
                    t = time.monotonic()
                    client.build_spot(
                        PostflopSpot(
                            flop,
                            ex["range_oop"],
                            ex["range_ip"],
                            pot,
                            eff,
                            oop=flop_tree.sizes,
                            ip=flop_tree.sizes,
                            max_raises=flop_tree.max_raises,
                            add_allin=flop_tree.add_allin,
                            allin_threshold_pct=flop_tree.allin_threshold_pct,
                        )
                    )
                    st = client.solve(max_iterations=args.iterations, target_exploit_pct=args.target)
                    meta = {
                        "line": line,
                        "stack_bb": stack,
                        "pot": pot,
                        "effective_stack": eff,
                        "big_blind": BIG_BLIND,
                        "preflop_game": game.to_json(),
                        "tree": args.tree,
                        "iterations": st.get("iteration"),
                        "exploit_pct": st.get("exploit_pct"),
                        "gpu": st.get("gpu"),
                        "gtopen_commit": PINNED_COMMIT,
                        "solve_seconds": round(time.monotonic() - t, 1),
                    }
                    build_entry(client, flop, pot, meta).save(out)
                    print(
                        json.dumps(
                            {
                                "flop": flop,
                                **{
                                    k: meta[k]
                                    for k in (
                                        "line",
                                        "stack_bb",
                                        "iterations",
                                        "exploit_pct",
                                        "gpu",
                                        "solve_seconds",
                                    )
                                },
                            }
                        ),
                        flush=True,
                    )
                    done += 1
                    if args.limit and done >= args.limit:
                        return


if __name__ == "__main__":
    main()

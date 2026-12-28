"""How long does a three-player flop solve with the value networks take on this machine?
(docs/phase10-value-net.md, "Three players")

Needs only PyTorch, numpy and phevaluator, not the solver in tools/multiway_cfr.

  python scripts/multiway_net_speed.py --net multi_net_v3.pt --pair-net three_way_pair_net_v3.pt \\
      --lines three_way_lines.pkl --device cuda --out speed.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import torch

from apai.solvers.multiway_net import MultiFlopNetSolve, load_multi
from apai.solvers.value_net import FlopBoard, load_net

FLOPS = "Kh7d2c,9h8h6c,5c4h2d,Td8d6d"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--pair-net", required=True)
    ap.add_argument("--lines", required=True, help="the file of multiway_net.py lines")
    ap.add_argument("--line", default="3-handed SB/BB/BTN (2, 1, 1)")
    ap.add_argument("--flops", default=FLOPS)
    ap.add_argument("--iterations", default="100,200")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--compare", action="store_true", help="also solve the first flop on the CPU")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    dev, gpu = args.device, args.device.startswith("cuda")
    name = torch.cuda.get_device_name() if gpu else f"cpu, {torch.get_num_threads()} threads"
    print(name, "torch", torch.__version__, flush=True)
    with open(args.lines, "rb") as f:
        line = next(x for x in pickle.load(f) if x["name"] == args.line)
    ranges = np.stack(line["ranges"])

    def solve(flop: str, iterations: int, device: str) -> tuple[MultiFlopNetSolve, float, float]:
        def clock() -> float:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            return time.perf_counter()

        nets = load_multi(args.net, device), load_net(args.pair_net, device)
        t0 = clock()
        board = FlopBoard([flop[i : i + 2] for i in (0, 2, 4)], device)
        t1 = clock()
        s = MultiFlopNetSolve(board, ranges, line["pot"], line["stack"], *nets).run(iterations)
        return s, t1 - t0, clock() - t1

    flops = args.flops.split(",")
    solve(flops[0], 3, dev)  # the first call loads kernels
    rows = []
    for n in (int(x) for x in args.iterations.split(",")):
        for flop in flops:
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            _, setup, seconds = solve(flop, n, dev)
            row = {"flop": flop, "iterations": n, "setup_s": round(setup, 2), "solve_s": round(seconds, 2)}
            if gpu:
                row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.compare:
        a, b = (solve(flops[0], 100, d)[0] for d in (dev, "cpu"))
        far = [
            float((a.average(i).cpu() - b.average(i)).abs().mul(b.range[b.nodes[i].player] > 0).mean())
            for i in a.total
        ]
        print("mean difference of the action frequencies, against the CPU:", f"{max(far):.5f} at most")
        rows.append({"cpu_difference": max(far)})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"device": name, "torch": torch.__version__, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()

"""Cross-check GTOpen against TexasSolver on the same turn/river spots.

TexasSolver (AGPL-3.0) is used only as an outside reference: it runs as a
separate program and none of its code enters this repository.

Two solvers can reach different equilibria, so the check compares what has
to agree at an equilibrium within the solve accuracy: the range-weighted
action frequencies at the root, and per-combo strategies (reported, not
asserted). Results go to experiments/<date>-cross-check/.

Usage:
  python scripts/cross_check_texassolver.py --gtopen-url http://127.0.0.1:3737 \
      --ts-dir path/to/TexasSolver-console [--ts-bin build/console_solver]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import tempfile
import time
from pathlib import Path

from apai.solvers.gtopen import GTOpenClient, PostflopSpot, StreetSizes

OOP = (
    "QQ:0.5,JJ:0.75,TT,99,88,77,66,55,44,33,22,AKo:0.25,AQs,AQo:0.75,AJs,AJo:0.75,ATs,ATo:0.75,"
    "A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQ,KJ,KTs,KTo:0.5,K9s,K8s,K7s,K6s,K5s,K4s:0.5,K3s:0.5,K2s:0.5,"
    "QJ,QTs,Q9s,Q8s,Q7s,JTs,JTo:0.5,J9s,J8s,T9s,T8s,T7s,98s,97s,96s,87s,86s,76s,75s,65s,64s,54s,53s,43s"
)
IP = (
    "AA,KK,QQ,JJ,TT,99:0.75,88:0.75,77:0.5,66:0.25,55:0.25,AK,AQs,AQo:0.75,AJs,AJo:0.5,ATs:0.75,"
    "A6s:0.25,A5s:0.75,A4s:0.75,A3s:0.5,A2s:0.5,KQs,KQo:0.5,KJs,KTs:0.75,K5s:0.25,K4s:0.25,QJs:0.75,"
    "QTs:0.75,Q9s:0.5,JTs:0.75,J9s:0.75,J8s:0.75,T9s:0.75,T8s:0.75,T7s:0.75,98s:0.75,97s:0.75,96s:0.5,"
    "87s:0.75,86s:0.5,85s:0.5,76s:0.75,75s:0.5,65s:0.75,64s:0.5,54s:0.75,53s:0.5,43s:0.5"
)
SPOTS = [
    ("Qs,Jh,2h,8d,3c", 50, 200),
    ("Ks,7d,2c,2h,Ts", 60, 150),
    ("9h,8h,4c,Ah,5s", 40, 160),
    ("Qs,Jh,2h,8d", 50, 200),
]
BET, RAISE, ALLIN_THRESHOLD = [50, 100], [100], 0.67
ACCURACY_PCT, MAX_ITERS = 0.3, 1000


def ts_config(board: str, pot: float, stack: float, out: Path) -> str:
    lines = [f"set_pot {pot}", f"set_effective_stack {stack}", f"set_board {board}"]
    lines += [f"set_range_ip {IP}", f"set_range_oop {OOP}"]
    for who in ("oop", "ip"):
        for street in ("flop", "turn", "river"):
            lines.append(f"set_bet_sizes {who},{street},bet,{','.join(map(str, BET))}")
            lines.append(f"set_bet_sizes {who},{street},raise,{','.join(map(str, RAISE))}")
            lines.append(f"set_bet_sizes {who},{street},allin")
    lines += [
        f"set_allin_threshold {ALLIN_THRESHOLD}",
        "build_tree",
        "set_thread_num 4",
        f"set_accuracy {ACCURACY_PCT}",
        f"set_max_iteration {MAX_ITERS}",
        "set_print_interval 20",
        "set_use_isomorphism 1",
        "start_solve",
        "set_dump_rounds 2",
        f"dump_result {out}",
    ]
    return "\n".join(lines) + "\n"


def run_ts(ts_dir: Path, ts_bin: Path, board: str, pot: float, stack: float) -> tuple[dict, float, str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        cfg = Path(tmp) / "in.txt"
        cfg.write_text(ts_config(board, pot, stack, out), encoding="utf-8")
        t = time.monotonic()
        log = subprocess.run(
            [str(ts_bin), "-i", str(cfg)], cwd=ts_dir, capture_output=True, text=True, check=True
        ).stdout
        secs = time.monotonic() - t
        expl = [ln for ln in log.splitlines() if "exploitability" in ln.lower()]
        return json.loads(out.read_text(encoding="utf-8")), secs, (expl[-1].strip() if expl else "")


def run_gtopen(client: GTOpenClient, board: str, pot: float, stack: float) -> tuple[dict, dict, float]:
    sizes = [StreetSizes(BET, RAISE) for _ in range(3)]
    spot = PostflopSpot(
        board.replace(",", ""),
        OOP,
        IP,
        pot,
        stack,
        oop=sizes,
        ip=sizes,
        allin_threshold_pct=ALLIN_THRESHOLD * 100,
        add_allin=True,
        max_raises=4,
    )
    client.build_spot(spot)
    t = time.monotonic()
    status = client.solve(max_iterations=MAX_ITERS, target_exploit_pct=ACCURACY_PCT)
    secs = time.monotonic() - t
    return (
        client.node([]),
        {"iteration": status.get("iteration"), "exploit_pct": status.get("exploit_pct")},
        secs,
    )


def _key(label: str, kind: str | None = None, amount: float | None = None) -> str:
    """Common action key: CHECK, CALL, FOLD, BET <chips>, RAISE <chips>."""
    if kind is None:  # TexasSolver label, e.g. "BET 25.000000"
        parts = label.split()
        return parts[0] if len(parts) == 1 else f"{parts[0]} {round(float(parts[1]))}"
    kind = kind.upper()
    return (
        kind
        if kind in ("CHECK", "CALL", "FOLD")
        else f"{'RAISE' if 'RAISE' in kind else 'BET'} {round(amount)}"
    )


def compare(g_node: dict, ts_node: dict, player: int) -> dict:
    g_keys = [_key(a["label"], a["kind"], a["amount"]) for a in g_node["actions"]]
    ts_keys = [_key(a) for a in ts_node["actions"]]
    hands = {}
    for h in g_node["players"][player]["hands"]:
        hands[frozenset((h["combo"][:2], h["combo"][2:]))] = (
            h["weight"],
            dict(zip(g_keys, h["strategy"], strict=True)),
        )
    agg_g = dict.fromkeys(set(g_keys) | set(ts_keys), 0.0)
    agg_t = dict(agg_g)
    tv_sum = w_sum = 0.0
    for combo, probs in ts_node["strategy"]["strategy"].items():
        key = frozenset((combo[:2], combo[2:]))
        if key not in hands:
            continue
        w, g = hands[key]
        t = dict(zip(ts_keys, probs, strict=True))
        for k in agg_g:
            agg_g[k] += w * g.get(k, 0.0)
            agg_t[k] += w * t.get(k, 0.0)
        tv_sum += w * 0.5 * sum(abs(g.get(k, 0.0) - t.get(k, 0.0)) for k in agg_g)
        w_sum += w
    return {
        "actions_gtopen": g_keys,
        "actions_texassolver": ts_keys,
        "freq_gtopen": {k: round(v / w_sum, 4) for k, v in agg_g.items()},
        "freq_texassolver": {k: round(v / w_sum, 4) for k, v in agg_t.items()},
        "max_freq_diff": round(max(abs(agg_g[k] - agg_t[k]) / w_sum for k in agg_g), 4),
        "mean_combo_tv_distance": round(tv_sum / w_sum, 4),
        "combos": int(w_sum and len(hands)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gtopen-url", default="http://127.0.0.1:3737")
    ap.add_argument("--ts-dir", type=Path, required=True)
    ap.add_argument("--ts-bin", type=Path, default=Path("build/console_solver"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    client = GTOpenClient(args.gtopen_url, timeout=3600)
    ts_bin = args.ts_bin if args.ts_bin.is_absolute() else args.ts_dir / args.ts_bin
    results = []
    for board, pot, stack in SPOTS:
        g_root, g_status, g_secs = run_gtopen(client, board, pot, stack)
        g_check = client.node([("action", 0)])
        ts, ts_secs, ts_expl = run_ts(args.ts_dir, ts_bin, board, pot, stack)
        row = {
            "board": board,
            "pot": pot,
            "stack": stack,
            "gtopen": {**g_status, "seconds": round(g_secs, 1)},
            "texassolver": {"seconds": round(ts_secs, 1), "log": ts_expl},
            "oop_root": compare(g_root, ts, 0),
            "ip_after_check": compare(g_check, ts["childrens"]["CHECK"], 1),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out = args.out or Path("experiments") / f"{dt.date.today():%Y%m%d}-cross-check" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"settings": {"bet": BET, "raise": RAISE, "accuracy_pct": ACCURACY_PCT}, "spots": results},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()

"""Train the turn value network (docs/phase10-value-net.md) on turns solved by GTOpen.

    gen    random turns, solved to the river by gto-server -> npz shards
    policy the same, with ranges taken from flop solves that use the current network (ReBeL's loop)
    train  fit TurnNet to the shards

The game is the flop library's: 100bb heads-up, FLOP_TREE sizes after the flop.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from apai.solvers.gtopen import GTOpenServer, PreflopGame
from apai.solvers.postflop import FLOP_TREE, StreetSolve
from apai.solvers.preflop import PreflopSolution
from apai.solvers.preflop_read import STRENGTH
from apai.solvers.ranges import class_index
from apai.solvers.value_net import (
    CARDS,
    COMBOS,
    HAS,
    N,
    flop_tree,
    format_range,
    hand_scores,
    parse_range,
    percentiles,
    turn_features,
)

# never trained on, in any suits: the flops of the final check
TEST_FLOPS = ["Kh7d2c", "AsQd4c", "9h8h6c", "7s7d3c", "5c4h2d", "Td8d6d", "KsJs5h", "Ad9s9c"]
# the same for the second network, chosen after the first check
TEST_FLOPS_2 = ["6h5s3d", "Js8s4c", "QcTc9d", "8d8h4s", "AhKd5h", "7c6c2c", "Th6d4s", "KcQd9s"]
LINES = [(1, 0), (2, 1), (2, 2, 1), (1, 1, 1)]  # 4-bet pots: an all-in on the flop, not covered
LINE_ODDS = [0.25, 0.4, 0.22, 0.13]
CLASS = np.array([class_index(c[:2], c[2:]) for c in COMBOS])
HAND_ID = {c[:2] + c[2:]: i for i, c in enumerate(COMBOS)} | {c[2:] + c[:2]: i for i, c in enumerate(COMBOS)}


def flop_key(cards: tuple[int, ...]) -> tuple:
    """A flop up to a renaming of the suits."""
    best = None
    for perm in _PERMS:
        k = tuple(sorted(c // 4 * 4 + perm[c % 4] for c in cards))
        best = k if best is None or k < best else best
    return best


_PERMS = [
    (a, b, c, d)
    for a in range(4)
    for b in range(4)
    for c in range(4)
    for d in range(4)
    if len({a, b, c, d}) == 4
]
_TEST = {flop_key(tuple(CARDS.index(f[i : i + 2]) for i in (0, 2, 4))) for f in TEST_FLOPS + TEST_FLOPS_2}


def random_flop(rng) -> list[int]:
    while True:
        f = [int(c) for c in rng.choice(52, 3, replace=False)]
        if flop_key(tuple(f)) not in _TEST:
            return f


def random_turn(rng) -> list[int]:
    """Four cards that hold no test flop, whichever card came last."""
    while True:
        b = [int(c) for c in rng.choice(52, 4, replace=False)]
        if all(flop_key(tuple(b[:k] + b[k + 1 :])) not in _TEST for k in range(4)):
            return b


def preflop_lines(client) -> dict[tuple, dict]:
    sol = PreflopSolution.solve(client, PreflopGame.heads_up(100))
    out = {}
    for line in LINES:
        e = sol.nodes[line].export
        out[line] = {
            "ranges": (parse_range(e["range_oop"]), parse_range(e["range_ip"])),
            "pot": e["pot_bb"],
            "stack": e["eff_stack_bb"],
        }
    return out


# ------------------------------------------------------------------ made-up play before the turn
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def perturb_preflop(rng, w: np.ndarray) -> np.ndarray:
    """Other preflop habits: tighter, looser or uneven versions of the range."""
    if rng.random() < 0.4:
        return w
    s = STRENGTH[CLASS]
    order = np.argsort(np.argsort(s)) / N
    out = np.maximum(w, rng.choice([0, 0, 0.3]) * rng.random())
    if rng.random() < 0.6:
        out = out * sigmoid((order - rng.uniform(0, 0.7)) / rng.uniform(0.03, 0.2))
    if rng.random() < 0.4:
        out = out * np.exp(-rng.exponential(0.8) * rng.random(169))[CLASS]
    return out


def flop_filter(rng, strength: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """How often each hand would take one flop action: betting, calling or checking styles."""
    a, soft = rng.uniform(0.2, 0.9), rng.uniform(0.02, 0.15)
    x = strength + rng.uniform(0, 1.2) * np.maximum(spread - 0.35, 0)
    kind = rng.integers(4)
    if kind == 0:  # the strong hands
        p = sigmoid((x - a) / soft)
    elif kind == 1:  # strong hands and bluffs
        p = sigmoid((x - max(a, 0.55)) / soft) + rng.uniform(0, 0.6) * sigmoid(
            (rng.uniform(0.2, 0.5) - x) / soft
        )
    elif kind == 2:  # the middle: hands that check or just call
        p = sigmoid((x - rng.uniform(0.1, 0.5)) / soft) * (
            1 - rng.uniform(0.3, 1) * sigmoid((x - max(a, 0.6)) / soft)
        )
    else:  # nearly everything
        p = np.ones(N)
    p = p * np.exp(-rng.exponential(0.25) * rng.random(169))[CLASS]
    c = rng.choice([0.0, 0.02, 0.1, 0.3])
    return c + (1 - c) * np.clip(p, 0, 1)


def made_up_spot(rng, lines) -> dict:
    board = random_turn(rng)
    line = lines[LINES[rng.choice(len(LINES), p=LINE_ODDS)]]
    pot, stack = line["pot"], line["stack"]
    sizes = FLOP_TREE.sizes[0]
    leaf = [n for n in flop_tree(pot, stack, sizes.bet, sizes.raise_, 1) if n.kind == "leaf"]
    put = leaf[rng.integers(len(leaf))].put[0]
    rest = [c for c in range(52) if c not in board[:3]]
    outs = np.array([[*board[:3], *rng.choice(rest, 2, replace=False)] for _ in range(60)])
    pct = percentiles(hand_scores(outs))
    n = np.maximum((~np.isnan(pct)).sum(0), 1)
    x = np.nan_to_num(pct)
    mean = x.sum(0) / n
    spread = 2 * np.sqrt(np.maximum((x**2).sum(0) / n - mean**2, 0))
    ranges, base = [], []
    for p in (0, 1):
        w = perturb_preflop(rng, line["ranges"][p])
        base.append(np.maximum(w, line["ranges"][p]) > 0.004)
        for _ in range(rng.integers(0, 3)):
            w = w * flop_filter(rng, mean, spread)
        ranges.append(w)
    k = np.exp(rng.normal(0, 0.1))
    return {"board": board, "ranges": ranges, "base": base, "pot": pot + 2 * put, "stack": (stack - put) * k}


# ------------------------------------------------------------------ the answers
def solve_spot(client, spot: dict, iterations: int, target: float) -> dict | None:
    """Values of every hand at the start of the turn, from a solve to the river. Hands that would
    not be here keep a small weight, so they get a value too."""
    dead = HAS[:, spot["board"]].sum(1) > 0
    weights = []
    for w, base in zip(spot["ranges"], spot["base"], strict=True):
        w = np.where(dead, 0, w)
        if w.max() <= 0 or (w > 0.02 * w.max()).sum() < 8:
            return None
        weights.append(np.where(base & ~dead, np.maximum(w / w.max(), 0.002), 0))
    pot, stack = spot["pot"], spot["stack"]
    s = StreetSolve.solve(
        client,
        [CARDS[c] for c in spot["board"]],
        format_range(weights[0]),
        format_range(weights[1]),
        pot,
        stack,
        FLOP_TREE,
        iterations,
        target,
    )
    ev, eq = np.full((2, N), np.nan, np.float16), np.zeros((2, N), np.float16)
    for p in (0, 1):
        for h in s.node(())["players"][p]["hands"]:
            i = HAND_ID[h["combo"]]
            if h["valid"] > 1e-6:
                ev[p, i], eq[p, i] = h["ev"] / pot, h["eq"]
    return {
        "board": np.array(spot["board"], np.uint8),
        "spr": np.float32(stack / pot),
        "weight": np.stack(weights).astype(np.float16),
        "ev": ev,
        "eq": eq,
        "features": np.round(turn_features(spot["board"]) * 255).astype(np.uint8),
        "exploit": np.float32(s.status["exploit_pct"]),
    }


def write_shard(out: Path, name: str, rows: list[dict]) -> None:
    tmp = out / f".{name}.tmp.npz"
    np.savez(tmp, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    tmp.rename(out / f"{name}.npz")


def cmd_gen(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    end = time.time() + args.minutes * 60
    source = policy_spots(rng, args.net, args.bend) if args.net else None
    rows, k = [], 0
    with GTOpenServer(threads=1) as client:
        cache = out / "preflop.pkl"
        if cache.exists():
            lines = pickle.loads(cache.read_bytes())
        else:
            lines = preflop_lines(client)
            cache.write_bytes(pickle.dumps(lines))
        while time.time() < end:
            spot = source(lines) if source else made_up_spot(rng, lines)
            row = solve_spot(client, spot, args.iterations, args.target)
            if row is None:
                continue
            rows.append(row)
            if len(rows) == args.shard:
                write_shard(out, f"{args.tag}-{args.seed}-{k:04d}", rows)
                print(
                    k,
                    time.strftime("%H:%M:%S"),
                    "exploit %",
                    np.mean([r["exploit"] for r in rows]),
                    flush=True,
                )
                rows, k = [], k + 1


def policy_spots(rng, net_path: str, bend: float, per_flop: int = 48):
    """Turns reached in flop solves with the current network, at a random moment of the solve.
    ``bend``: share of the solves in which one line of play is made attractive (a bonus for its
    actions), so that lines an equilibrium rarely takes come up with the ranges they would have.
    These solves take most of their turns from raised pots, where errors cost most."""
    import torch

    from apai.solvers.value_net import FlopBoard, FlopNetSolve, load_net

    torch.set_num_threads(1)
    net = load_net(net_path)
    queue: list[dict] = []

    def refill(lines) -> None:
        flop = random_flop(rng)
        board = FlopBoard([CARDS[c] for c in flop])
        sizes = FLOP_TREE.sizes[0]
        for _ in range(4):
            line = lines[LINES[rng.choice(len(LINES), p=LINE_ODDS)]]
            start = [perturb_preflop(rng, r) for r in line["ranges"]]
            base = [np.maximum(a, r) > 0.004 for a, r in zip(start, line["ranges"], strict=True)]
            s = FlopNetSolve(board, tuple(start), line["pot"], line["stack"], net, sizes.bet, sizes.raise_)
            odds = np.ones(len(s.leaves))
            if rng.random() < bend:
                raised = s.leaf_put.numpy() > sizes.bet[0] / 100 * line["pot"] + 1e-6
                odds = np.where(raised, 4.0, 1.0)
                goal = s.leaves[rng.choice(len(s.leaves), p=odds / odds.sum())]
                s.bonus = {
                    (i, a): float(rng.uniform(-0.05, 0.35)) * line["pot"] for i, a in line_to(s.nodes, goal)
                }
            odds = odds / odds.sum()
            for steps in (int(rng.integers(1, 12)), int(rng.integers(10, 60))):
                s.run(steps)
                for _ in range(per_flop // 8):
                    leaf, t = int(rng.choice(len(s.leaves), p=odds)), int(rng.integers(len(board.turns)))
                    full = np.zeros((2, N), np.float32)
                    full[:, board.live] = s.last_reach[t, leaf].numpy()
                    queue.append(
                        {
                            "board": [*flop, board.turns[t]],
                            "ranges": list(full),
                            "base": base,
                            "pot": float(s.leaf_pot[leaf]),
                            "stack": stack_left(s, leaf) * float(np.exp(rng.normal(0, 0.05))),
                        }
                    )
        rng.shuffle(queue)

    def draw(lines) -> dict:
        while not queue:
            refill(lines)
        return queue.pop()

    return draw


def line_to(nodes, goal: int) -> list[tuple[int, int]]:
    """The (decision, action) steps from the root to node ``goal``."""
    for i, n in enumerate(nodes):
        if goal in n.children:
            return [*line_to(nodes, i), (i, n.children.index(goal))]
    return []


def stack_left(s, leaf: int) -> float:
    return float(s.stack - s.leaf_put[leaf])


# ------------------------------------------------------------------ training
def cmd_train(args) -> None:
    import torch

    from apai.solvers.value_net import COMPAT, TurnNet, load_net, save_net

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    files = sorted(f for d in args.data for f in Path(d).glob("*.npz") if not f.name.startswith("."))
    parts = [np.load(f) for f in files]
    data = {
        k: np.concatenate([p[k] for p in parts]) for k in ("weight", "ev", "eq", "features", "spr", "board")
    }
    clean = [
        i
        for i, b in enumerate(data["board"])
        if all(flop_key(tuple(np.delete(b, k))) not in _TEST for k in range(4))
    ]
    data = {k: v[clean] for k, v in data.items()}
    n = len(data["spr"])
    order = np.random.default_rng(1).permutation(n)
    held, order = order[: args.held], order[args.held :]
    if args.limit:
        order = order[: args.limit]
    print(f"{n} turns, {len(order)} to train on", flush=True)
    compat = torch.from_numpy(COMPAT)
    net = load_net(args.start).train() if args.start else TurnNet(k=args.k, width=args.width, mix=args.mix)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * len(order) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps + 1, pct_start=0.05)

    def batch(idx):
        w = torch.from_numpy(data["weight"][idx].astype(np.float32))
        ev = torch.from_numpy(data["ev"][idx].astype(np.float32))
        known = ~torch.isnan(ev)
        mass = (w.flip(1) @ compat) * w
        w = w / w.sum(-1, keepdim=True)
        f = torch.from_numpy(data["features"][idx].astype(np.float32) / 255)
        eq = torch.from_numpy(data["eq"][idx].astype(np.float32))
        return f, w, eq, torch.from_numpy(data["spr"][idx]), torch.nan_to_num(ev), known, mass

    def errors(idx) -> dict:
        net.eval()
        tot = {"net": 0.0, "checked down": 0.0}
        with torch.no_grad():
            for i in range(0, len(idx), 64):
                f, w, eq, spr, ev, known, mass = batch(np.sort(idx[i : i + 64]))
                out = zero_sum(net(f, w, eq, spr), mass)
                for name, v in (("net", out), ("checked down", eq)):
                    tot[name] += float(((v - ev).abs() * w * known).sum((1, 2)).sum()) / 2
        net.train()
        return {k: round(100 * v / len(idx), 2) for k, v in tot.items()}

    from apai.solvers.value_net import zero_sum

    rng = np.random.default_rng(2)
    t0, done, run = time.time(), 0, 0.0
    for epoch in range(args.epochs):
        perm = rng.permutation(order)
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            f, w, eq, spr, ev, known, mass = batch(np.sort(perm[i : i + args.batch]))
            out = zero_sum(net(f, w, eq, spr), mass)
            loss = nn_huber(out - ev)
            flat = known / known.sum(-1, keepdim=True)
            loss = (loss * (0.5 * w * known + 0.5 * flat)).sum((1, 2)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if done < steps:
                sched.step()
            done += 1
            run += loss.item()
        print(
            f"epoch {epoch} {time.time() - t0:.0f}s loss {run / max(1, len(perm) // args.batch):.5f} "
            f"held-out error, % of pot: {errors(held)}",
            flush=True,
        )
        run = 0.0
        save_net(net, args.out, turns=len(order))


def nn_huber(d, delta: float = 0.25):
    a = d.abs()
    return (a <= delta) * d**2 / 2 + (a > delta) * delta * (a - delta / 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--tag", default="gen")
    g.add_argument("--minutes", type=float, default=10)
    g.add_argument("--shard", type=int, default=100)
    g.add_argument("--iterations", type=int, default=60)
    g.add_argument("--target", type=float, default=0.5, help="stop at this exploitability, percent of pot")
    g.add_argument("--net", help="take the ranges from flop solves with this network")
    g.add_argument("--bend", type=float, default=0.7, help="share of those solves with a line favoured")
    g.set_defaults(run=cmd_gen)
    t = sub.add_parser("train")
    t.add_argument("data", nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument("--start", help="go on from this network")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1.5e-3)
    t.add_argument("--held", type=int, default=500)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--k", type=int, default=128)
    t.add_argument("--width", type=int, default=512)
    t.add_argument("--mix", type=int, default=0, help="size of the per-hand network, 0: none")
    t.add_argument("--threads", type=int, default=4)
    t.set_defaults(run=cmd_train)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

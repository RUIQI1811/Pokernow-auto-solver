"""Train the three-player turn value network (docs/phase10-value-net.md, "Three players").

    lines  three-way flops of 3- and 4-handed 100bb preflop solves (needs gto-server) -> pickle
    gen    random three-way turns, solved to the river by tools/multiway_cfr -> npz shards;
           with --net the ranges come from flop solves that use the current network, and the turns
           with one player gone go to <out>/pairs for the heads-up network (value_net.py train)
    train  fit MultiTurnNet to the shards

Turn and river have FLOP_TREE's sizes, as for the heads-up network (scripts/value_net.py).
"""

from __future__ import annotations

import argparse
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from value_net import (
    _TEST,
    CLASS,
    flop_filter,
    flop_key,
    line_to,
    nn_huber,
    perturb_preflop,
    random_flop,
    random_turn,
    sigmoid,
    write_shard,
)

from apai.solvers.gtopen import GTOpenServer, PreflopGame
from apai.solvers.multiway_cfr import MultiwayCfr, Shape
from apai.solvers.multiway_net import MultiFlopNetSolve, MultiTurnNet, dealt, flop_tree, load_multi, share_pot
from apai.solvers.preflop import LazyPreflop
from apai.solvers.preflop_read import STRENGTH
from apai.solvers.value_net import (
    CARDS,
    COMPAT,
    HAS,
    FlopBoard,
    N,
    hand_scores,
    load_net,
    percentiles,
    save_net,
    turn_features,
)

SHAPE = Shape()


# ------------------------------------------------------------------ where the hands come from
def cmd_lines(args) -> None:
    out = []
    with GTOpenServer(threads=args.threads) as client:
        client.timeout = 3600
        for n in (int(x) for x in args.players.split(",")):
            pf = LazyPreflop.solve(client, PreflopGame.ring(n, 100), args.iterations, args.gap)
            pos, todo = pf.game.positions, [()]
            while todo:
                path = todo.pop()
                raw = client.preflop_node(list(path))
                node = pf.node(path)
                if node is None or raw["branch_probability"] < 1e-5 or len(node.live) < 3:
                    continue
                if node.kind == "action":
                    todo += [(*path, a) for a in range(len(node.actions))]
                elif len(node.live) == 3 and raw["spr"] > 3:
                    order = sorted(node.live, key=lambda p: (pos.index(p) - (n - 2)) % n)
                    out.append(
                        {
                            "name": f"{n}-handed {'/'.join(order)} {path}",
                            "ranges": np.stack([np.array(node.reaches[p])[CLASS] for p in order]),
                            "pot": float(raw["pot"]),
                            "stack": 100 - max(raw["invested"]),
                            "odds": float(raw["branch_probability"]),
                        }
                    )
    for x in out:
        print(x["name"], "combos", x["ranges"].sum(1).round(), "pot", x["pot"], f"{x['odds']:.2%}")
    Path(args.out).write_bytes(pickle.dumps(out))


def some_line(rng, lines) -> dict:
    """A line, common ones more often, with other preflop habits mixed in."""
    odds = np.array([x["odds"] for x in lines]) ** 0.3
    line = lines[rng.choice(len(lines), p=odds / odds.sum())]
    ranges = []
    for r in line["ranges"]:
        w = perturb_preflop(rng, r.astype(np.float32))
        if w.sum() < 40 or rng.random() < 0.15:  # a call the solve hardly makes, but players do
            order = np.argsort(np.argsort(STRENGTH[CLASS])) / N
            top, wide, soft = rng.uniform(0.75, 1.0), rng.uniform(0.1, 0.6), rng.uniform(0.02, 0.1)
            band = sigmoid((order - top + wide) / soft) * sigmoid((top + 0.05 - order) / soft)
            w = np.maximum(w, band)
        ranges.append(w)
    return {"ranges": ranges, "pot": line["pot"], "stack": line["stack"]}


def made_up_spot(rng, lines) -> dict:
    board, line = random_turn(rng), some_line(rng, lines)
    leaves = [n for n in flop_tree(line["pot"], line["stack"], SHAPE) if n.kind == "leaf" and all(n.live)]
    # checked, bet and called, or raised: about a third each
    levels = sorted({round(n.put[0], 4) for n in leaves})
    put = levels[rng.integers(len(levels))]
    rest = [c for c in range(52) if c not in board[:3]]
    outs = np.array([[*board[:3], *rng.choice(rest, 2, replace=False)] for _ in range(60)])
    pct = percentiles(hand_scores(outs))
    n = np.maximum((~np.isnan(pct)).sum(0), 1)
    x = np.nan_to_num(pct)
    mean = x.sum(0) / n
    spread = 2 * np.sqrt(np.maximum((x**2).sum(0) / n - mean**2, 0))
    ranges = []
    for w in line["ranges"]:
        for _ in range(rng.integers(0, 3) if put else rng.integers(0, 2)):
            w = w * flop_filter(rng, mean, spread)
        ranges.append(w)
    return {
        "board": board,
        "ranges": ranges,
        "pot": line["pot"] + 3 * put,
        "stack": (line["stack"] - put) * float(np.exp(rng.normal(0, 0.1))),
    }


def policy_spots(rng, net_path: str, pair_path: str, bend: float, three: int, two: int):
    """Turns reached in flop solves with the current networks, at a random moment of the solve.
    ``bend``: share of them with one line of play made attractive. ``three``, ``two``: turns with
    three and with two players left, per flop. Ends that matter more come up more often."""
    torch.set_num_threads(1)
    net, pair = load_multi(net_path), load_net(pair_path)
    queue: list[dict] = []

    def refill(lines) -> None:
        flop = random_flop(rng)
        board = FlopBoard([CARDS[c] for c in flop])
        for _ in range(4):
            line = some_line(rng, lines)
            s = MultiFlopNetSolve(
                board, np.stack(line["ranges"]), line["pot"], line["stack"], net, pair, SHAPE
            )  # fmt: skip
            goal = None
            if rng.random() < bend:
                goal = int(rng.choice([*s.three, *s.pairs]))
                s.bonus = {
                    (i, a): float(rng.uniform(-0.05, 0.35)) * line["pot"] for i, a in line_to(s.nodes, goal)
                }
            for steps in (int(rng.integers(3, 12)), int(rng.integers(10, 30))):
                s.run(steps)
                for ends, reach, count in ((s.three, s.last_reach, three), (s.pairs, s.last_pairs, two)):
                    pots = np.array([line["pot"] + sum(s.nodes[i].put) for i in ends])
                    often = reach.sum(-1).prod(-1).mean(0).double().numpy()
                    odds = np.sqrt(often / often.sum() * pots / pots.sum()) + 0.01
                    odds = odds * np.where(np.array(ends) == goal, 3, 1)
                    for _ in range(count // 8):
                        k = int(rng.choice(len(ends), p=odds / odds.sum()))
                        t, n = int(rng.integers(len(board.turns))), s.nodes[ends[k]]
                        full = np.zeros((3, N), np.float32)
                        full[:, board.live] = reach[t, k].numpy()
                        queue.append(
                            {
                                "board": [*flop, board.turns[t]],
                                "ranges": list(full),
                                "pot": line["pot"] + sum(n.put),
                                "stack": (line["stack"] - max(n.put)) * float(np.exp(rng.normal(0, 0.05))),
                                "live": n.live,
                            }
                        )
        rng.shuffle(queue)

    def draw(lines) -> dict:
        while not queue:
            refill(lines)
        return queue.pop()

    return draw


# ------------------------------------------------------------------ solving
def solve_spot(spot: dict, iterations: int) -> dict | None:
    w = np.stack(spot["ranges"]).astype(np.float32)
    w[:, HAS[:, spot["board"]].sum(1) > 0] = 0
    top = w.max(1, keepdims=True)
    if (top <= 1e-6).any():
        return None
    w = w / top
    w[w < 0.004] = 0
    if (w.sum(1) < 4).any():
        return None
    live = spot.get("live", (True,) * 3)
    s = MultiwayCfr(spot["board"], w, spot["pot"], spot["stack"], SHAPE, live=live).run(iterations)
    if not all(live):  # a row for the heads-up network, as scripts/value_net.py writes them
        a, b = (p for p in range(3) if live[p])
        eq = s.equity()
        return {
            "board": np.array(spot["board"], np.uint8),
            "spr": np.float32(spot["stack"] / spot["pot"]),
            "weight": w[[a, b]].astype(np.float16),
            "ev": (s.values()[[a, b]] / spot["pot"]).astype(np.float16),
            "eq": np.stack([eq[a, b - a - 1], eq[b, 2 - (b - a)]]).astype(np.float16),
            "features": np.round(turn_features(spot["board"]) * 255).astype(np.uint8),
        }
    return {
        "board": np.array(spot["board"], np.uint8),
        "spr": np.float32(spot["stack"] / spot["pot"]),
        "weight": w.astype(np.float16),
        "ev": (s.values() / spot["pot"]).astype(np.float16),
        "eq": s.equity().transpose(1, 0, 2).astype(np.float16),  # [next / after, player, hand]
        "features": np.round(turn_features(spot["board"]) * 255).astype(np.uint8),
        "gap": np.float32(s.gaps().mean()) if spot.get("check") else np.float32(np.nan),
    }


def cmd_gen(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    end = time.time() + args.minutes * 60
    lines = pickle.loads(Path(args.lines).read_bytes())
    draw = policy_spots(rng, args.net, args.pair_net, args.bend, args.three, args.two) if args.net else None
    rows, k = {2: [], 3: []}, 0
    while time.time() < end:
        spot = draw(lines) if draw else made_up_spot(rng, lines)
        kind = sum(spot.get("live", (1, 1, 1)))
        spot["check"] = len(rows[kind]) % 25 == 0  # the gap costs two more passes
        row = solve_spot(spot, args.iterations)
        if row is None:
            continue
        rows[kind].append(row)
        if len(rows[kind]) == args.shard:
            folder = out if kind == 3 else out / "pairs"
            folder.mkdir(exist_ok=True)
            write_shard(folder, f"{args.tag}-{args.seed}-{k:04d}", rows[kind])
            print(k, time.strftime("%H:%M:%S"), f"{kind} players", flush=True)
            rows[kind], k = [], k + 1


# ------------------------------------------------------------------ training
class Data:
    def __init__(self, folders: list[str]):
        files = sorted(f for d in folders for f in Path(d).glob("*.npz") if not f.name.startswith("."))
        parts = [np.load(f) for f in files]
        keys = ("weight", "ev", "eq", "features", "spr", "board")
        self.x = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        clean = [
            i
            for i, b in enumerate(self.x["board"])
            if all(flop_key(tuple(np.delete(b, k))) not in _TEST for k in range(4))
        ]
        self.x = {k: v[clean] for k, v in self.x.items()}
        self.compat, self.has = torch.from_numpy(COMPAT), torch.from_numpy(HAS)

    def __len__(self) -> int:
        return len(self.x["spr"])

    def split(self, held: int) -> tuple[np.ndarray, np.ndarray]:
        """(held out, to train on). Whole flops are held out: turns out of one flop solve are alike."""
        order = np.random.default_rng(1).permutation(len(self))
        flops = [flop_key(tuple(self.x["board"][i][:3])) for i in order]
        size, out = Counter(flops), set()
        for f in flops:
            if sum(size[x] for x in out) >= held:
                break
            out.add(f)
        inside = np.array([f in out for f in flops])
        return order[inside], order[~inside]

    def batch(self, idx: np.ndarray):
        get = lambda k: torch.from_numpy(self.x[k][idx].astype(np.float32))  # noqa: E731
        w, ev = get("weight"), get("ev")
        known = ~torch.isnan(ev)
        mass = w * dealt(w, w @ self.compat, self.has)
        w = w / w.sum(-1, keepdim=True)
        return (get("features") / 255, w, get("eq"), get("spr")), torch.nan_to_num(ev), known, mass


def errors(net, data: Data, idx: np.ndarray) -> dict[str, float]:
    """Average error of a hand's value, % of the pot, over the hands as they are dealt."""
    net.eval()
    tot = {"net": 0.0, "checked down": 0.0}
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            x, ev, known, mass = data.batch(np.sort(idx[i : i + 64]))
            down = share_pot(x[2][:, 0] * x[2][:, 1], mass)
            for name, v in (("net", share_pot(net(*x), mass)), ("checked down", down)):
                tot[name] += float(((v - ev).abs() * x[1] * known).sum()) / 3
    net.train()
    return {k: round(100 * v / len(idx), 2) for k, v in tot.items()}


def cmd_train(args) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    data = Data(args.data)
    held, order = data.split(args.held)
    if args.limit:
        order = order[: args.limit]
    print(f"{len(data)} turns, {len(order)} to train on", flush=True)
    net = load_multi(args.start).train() if args.start else MultiTurnNet(k=args.k, width=args.width)
    if args.hand:  # start from the hand functions of the heads-up network
        old = load_net(args.hand).hand.state_dict()
        if all(net.hand.state_dict()[k].shape == v.shape for k, v in old.items()):
            net.hand.load_state_dict(old)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * (len(order) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps + 1, pct_start=0.05)
    rng, t0 = np.random.default_rng(2), time.time()
    for epoch in range(args.epochs):
        perm, run = rng.permutation(order), 0.0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            x, ev, known, mass = data.batch(np.sort(perm[i : i + args.batch]))
            loss = nn_huber(share_pot(net(*x), mass) - ev)
            flat = known / known.sum(-1, keepdim=True)
            loss = (loss * (0.5 * x[1] * known + 0.5 * flat)).sum((1, 2)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        if epoch % args.every == args.every - 1 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch} {time.time() - t0:.0f}s loss {run / (len(perm) // args.batch):.5f} "
                f"held-out error, % of pot: {errors(net, data, held)}",
                flush=True,
            )
            save_net(net, args.out, turns=len(order))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lines")
    p.add_argument("--out", required=True)
    p.add_argument("--players", default="3,4")
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--gap", type=float, default=0.03)
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(run=cmd_lines)
    g = sub.add_parser("gen")
    g.add_argument("--lines", required=True, help="the pickle written by lines")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--tag", default="gen")
    g.add_argument("--minutes", type=float, default=10)
    g.add_argument("--shard", type=int, default=100)
    g.add_argument("--iterations", type=int, default=30)
    g.add_argument("--net", help="take the ranges from flop solves with this network")
    g.add_argument("--pair-net", help="the heads-up network, needed with --net")
    g.add_argument("--bend", type=float, default=0.7, help="share of those solves with a line favoured")
    g.add_argument("--three", type=int, default=64, help="with --net: three-player turns per flop")
    g.add_argument("--two", type=int, default=240, help="with --net: turns with one player gone, per flop")
    g.set_defaults(run=cmd_gen)
    t = sub.add_parser("train")
    t.add_argument("data", nargs="+")
    t.add_argument("--out", required=True)
    t.add_argument("--start", help="go on from this network")
    t.add_argument("--hand", help="heads-up network to take the hand functions from")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--every", type=int, default=1, help="epochs between two checks")
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1.5e-3)
    t.add_argument("--held", type=int, default=300)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--k", type=int, default=128)
    t.add_argument("--width", type=int, default=512)
    t.add_argument("--threads", type=int, default=4)
    t.set_defaults(run=cmd_train)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

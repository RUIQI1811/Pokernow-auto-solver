"""Train the read of :mod:`apai.modeling.trained_read` on public heads-up hands of people.

Needs torch (not a dependency of the project) and the ``.phhs`` files of docs/phase11-human-bots.md:

    python scripts/train_read.py prepare data/train PS.phhs PTY.phhs
    python scripts/train_read.py prepare data/test PS.phhs FTP.phhs ABS.phhs --test
    python scripts/train_read.py train data/train --minutes 25 --out src/apai/modeling/trained_read.npz
    python scripts/train_read.py check data/test

``prepare`` keeps one person in five out of the training data; ``--test`` prepares only those, with their hands
in order. ``check`` follows each of them hand by hand: how well does the read foretell his next action, starting
from the average person and refitted at 25, 50, 100, 200, 400 and 600 hands?

The network learns from what an opponent sees. The chance of a hand's actions is averaged over the cards the player
could have held (only the true ones when he showed them), and the player's own vector is learned along with the
network, held to a normal distribution so that a new opponent can start at zero.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.data.phh import read_hands
from apai.modeling.line_state import (
    N_ACTIONS,
    N_HAND,
    N_PUBLIC,
    RUNOUTS,
    board_strength,
    preflop_features,
    walk,
    with_strength,
)
from apai.modeling.trained_read import COMBOS_PER_HAND, MODEL_FILE, Belief, Seen, TrainedRead, could_hold

DECISIONS = 8  # per hand; the rest of a longer hand is dropped
STACKS = (40, 400)  # effective stacks used, in big blinds
FIT_AT = (0, 25, 50, 100, 200, 400, 600)
PARTS = 12
# Folded cards are never shown, so the hands alone cannot tell who folds: against a huge bet, where nearly everyone
# folds, "strong hands fold too" explains them as well as "he had no strong hand". Training therefore charges for
# folding hands that beat more than this share of all hands, the more the closer to the nuts.
STRONG = 0.92


def held_out(name: str) -> bool:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 10 < 2


# ------------------------------------------------------------------------------------------------------ prepare
def scan(job: tuple[str, int, bool]) -> tuple[str, dict[str, list[tuple[int, int, int]]]]:
    """Every hand of every player to use, in one part of a file: name -> (number in the part, part, seat)."""
    path, part, test = job
    hands = defaultdict(list)
    with open(path, encoding="utf-8") as lines:
        for n, h in enumerate(read_hands(lines, part=part, parts=PARTS)):
            if STACKS[0] <= min(h.starting_stacks) / h.big_blind <= STACKS[1]:
                for seat, name in enumerate(h.players):
                    if held_out(name) == test:
                        hands[name].append((n, part, seat))
    return path, dict(hands)


def pick(hands: dict[str, list], test: bool) -> list[tuple[int, int, int]]:
    """Test: the first 1200 hands of 45 people with 1000 or more. Training: up to 500 of everyone with 60 or more."""
    if test:
        long = sorted(k for k, v in hands.items() if len(v) >= 1000)
        return [x for k in random.Random(0).sample(long, min(45, len(long))) for x in sorted(hands[k])[:1200]]
    return [
        x
        for k, v in sorted(hands.items())
        if len(v) >= 60
        for x in random.Random(k).sample(sorted(v), min(len(v), 500))
    ]


def prepare_part(job: tuple[str, dict[int, list[int]], int, str]) -> int:
    path, use, part, out = job
    rng = np.random.default_rng(part)
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as lines:
        for n, h in enumerate(read_hands(lines, part=part, parts=PARTS)):
            if n not in use:
                continue
            try:
                steps = list(walk(h))
            except ValueError:  # the file has the actions in an impossible order
                continue
            now = [board_strength(tuple(h.board[:k]), RUNOUTS) for k in (3, 4, 5) if len(h.board) >= k]
            for seat in use[n]:
                mine = [(s, a) for s, a in steps if s.actor == seat][:DECISIONS]
                if not mine:
                    continue
                cards, shown = could_hold(h, seat, rng, COMBOS_PER_HAND)
                public = np.zeros((DECISIONS, N_PUBLIC), np.float16)
                action = np.full(DECISIONS, -1, np.int8)
                legal = np.zeros((DECISIONS, N_ACTIONS), bool)
                for k, (s, a) in enumerate(mine):
                    public[k], action[k], legal[k] = s.features(), a, s.legal()
                    legal[k, a] = True
                strength = np.zeros((3, len(cards), 2), np.float16)
                for k, x in enumerate(now):
                    strength[k] = x[cards]
                row = dict(
                    public=public, action=action, legal=legal, cards=cards.astype(np.int16), shown=shown
                )
                for k, v in {
                    **row,
                    "strength": strength,
                    "who": h.players[seat],
                    "order": n * PARTS + part,
                }.items():
                    rows[k].append(v)
    np.savez(Path(out) / f"{Path(path).stem}.{part}.npz", **{k: np.array(v) for k, v in rows.items()})
    return len(rows["who"])


def prepare(args: argparse.Namespace) -> None:
    Path(args.data).mkdir(parents=True, exist_ok=True)
    people: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with Pool() as pool:
        for path, hands in pool.imap_unordered(
            scan, [(f, k, args.test) for f in args.files for k in range(PARTS)]
        ):
            for name, seats in hands.items():
                people[path][name] += seats
        use: dict[tuple[str, int], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        for path, hands in people.items():
            for n, part, seat in pick(hands, args.test):
                use[path, part][n].append(seat)
        jobs = [(path, dict(hands), part, args.data) for (path, part), hands in use.items()]
        print("hands of players:", sum(pool.imap_unordered(prepare_part, jobs)))


def load(folder: str) -> dict[str, np.ndarray]:
    parts = [np.load(f) for f in sorted(Path(folder).glob("*.npz"))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


# -------------------------------------------------------------------------------------------------------- train
def train(args: argparse.Namespace) -> None:
    import torch
    from torch import nn

    data = load(args.data)
    n = len(data["action"])
    _, who, count = np.unique(data["who"], return_inverse=True, return_counts=True)
    print(f"{n} hands of {len(count)} players", flush=True)
    torch.manual_seed(0)
    public, action, legal, cards, strength, shown = (
        torch.tensor(data[k]) for k in ("public", "action", "legal", "cards", "strength", "shown")
    )
    who, share = torch.tensor(who), torch.tensor(1 / count, dtype=torch.float32)
    preflop = torch.tensor(preflop_features())
    dim, hidden, combos = args.dim, args.hidden, cards.shape[1]

    net = nn.ModuleDict(
        {
            "a": nn.Linear(N_PUBLIC + dim, hidden),
            "b": nn.Linear(N_HAND, hidden, bias=False),
            "g": nn.Linear(N_PUBLIC + dim, hidden),
            "c": nn.Linear(hidden, hidden),
            "d": nn.Linear(hidden, N_ACTIONS),
        }
    )
    players = nn.Embedding(len(count), dim)
    nn.init.normal_(players.weight, 0, 0.05)
    silu = nn.functional.silu

    def evidence(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Log chance of the actions of these hands, averaged over the cards that could be behind them; and, per hand,
        how often a player folds the very best hands after the flop (see ``STRONG``)."""
        act = action[rows]
        hand, k = torch.nonzero(act >= 0, as_tuple=True)
        now = public[rows][hand, k].float()
        street = now[:, :4].argmax(1)
        s = strength[rows][hand, (street - 1).clamp(min=0)].float()
        mean, spread = s[..., 0], s[..., 1]
        rest = torch.stack([mean, spread, mean**2, -torch.log(1.02 - mean) / 4], -1)
        x_hand = torch.cat([preflop[cards[rows][hand].long()], rest * (street > 0)[:, None, None]], -1)
        x = torch.cat([now, players(who[rows][hand])], 1)
        y = silu(net["a"](x)[:, None] + net["b"](x_hand) * (1 + net["g"](x))[:, None])
        out = net["d"](silu(net["c"](y)) + y)
        out = out.masked_fill(~legal[rows][hand, k][:, None], -1e9).log_softmax(-1)
        mine = out.gather(-1, act[hand, k].long()[:, None, None].expand(-1, combos, 1))[..., 0]
        total = torch.zeros(len(rows), combos).index_add(0, hand, mine)
        best = ((mean - STRONG) / (1 - STRONG)).clamp(min=0) * (street > 0)[:, None]
        folds = (best * out[..., 0].exp()).sum(1) / best.sum(1).clamp(min=1e-3)
        chance = torch.where(shown[rows], total[:, 0], total.logsumexp(1) - math.log(combos))
        return chance, folds.sum() / len(rows)

    order = torch.tensor(np.random.default_rng(0).permutation(n))
    test, rest = order[:20_000], order[20_000:]
    groups = [{"params": net.parameters(), "lr": 3e-3}, {"params": players.parameters(), "lr": 3e-2}]
    opt = torch.optim.Adam(groups)
    rates = [g["lr"] for g in groups]
    start, step, done = time.time(), 0, 0.0
    while done < 1:
        for rows in rest[torch.randperm(len(rest))].split(args.batch):
            done = (time.time() - start) / (60 * args.minutes)
            if done >= 1:
                break
            for g, rate in zip(opt.param_groups, rates, strict=True):
                g["lr"] = rate * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * done)) + 0.01)
            prior = 0.5 * (players(who[rows]) ** 2).sum(1) * share[who[rows]]
            chance, folds = evidence(rows)
            loss = (prior - chance).mean() + folds
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 500 == 0:
                print(
                    f"step {step} epoch {step * args.batch / len(rest):.1f} loss {loss.item():.4f}",
                    flush=True,
                )
    with torch.no_grad():
        print(
            "unseen hands, log chance:", torch.cat([evidence(r)[0] for r in test.split(2000)]).mean().item()
        )
    np.savez_compressed(args.out, **{k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()})


# -------------------------------------------------------------------------------------------------------- check
def foretold(model: TrainedRead, hand: Seen, z: np.ndarray) -> np.ndarray:
    """(decisions, 3) chance of fold, check or call, and bet or raise before each action of a hand, over the cards
    he could still hold after the actions before it. The cards he showed later are not used."""
    x = np.hstack([hand.public, np.tile(z.astype(np.float32), (len(hand.public), 1))])
    out, _ = model.logits(x, hand.hands @ model.w["b.weight"].T)
    out = np.where(hand.legal[:, None], out, -np.inf)
    p = np.exp(out - out.max(axis=2, keepdims=True))
    p /= p.sum(axis=2, keepdims=True)
    held = np.ones(p.shape[1])
    held[0] = not hand.shown
    rows = []
    for q, a in zip(p, hand.action, strict=True):
        mix = held @ q / held.sum()
        rows.append([mix[0], mix[1], mix[2:].sum()])
        held = held * q[:, a]
    return np.array(rows)


def follow(job: tuple[str, list[Seen]]) -> list[tuple[int, int, float, float]]:
    """(hands seen before, street, loss of the average person, loss of the fitted read) for each decision."""
    path, hands = job
    model = TrainedRead.load(path)
    belief, rows, begun = Belief.start(model.dim), [], 0
    for begin, end in zip(FIT_AT, (*FIT_AT[1:], len(hands)), strict=True):
        if begin >= len(hands):
            break
        belief, begun = model.fit(hands[begun:begin], belief), begin
        for h in hands[begin:end]:
            did = np.minimum(h.action, 2)
            k = np.arange(len(did))
            loss = [
                -np.log(np.maximum(foretold(model, h, v)[k, did], 1e-3))
                for v in (np.zeros(model.dim), belief.z)
            ]
            rows += zip([begin] * len(did), h.public[:, :4].argmax(1), *loss, strict=True)
    return rows


def check(args: argparse.Namespace) -> None:
    data = load(args.data)
    pre = preflop_features()
    people = defaultdict(list)
    for i in np.lexsort((data["order"], data["who"])):
        n = int((data["action"][i] >= 0).sum())
        cards, public = data["cards"][i], data["public"][i, :n].astype(np.float32)
        street = public[:, :4].argmax(1)
        s = data["strength"][i, np.maximum(street - 1, 0)].astype(np.float32)
        hands = np.stack(
            [
                with_strength(pre[cards], x)
                if k
                else np.hstack([pre[cards], np.zeros((len(cards), 4), np.float32)])
                for k, x in zip(street, s, strict=True)
            ]
        )
        seen = Seen(
            public, hands, data["legal"][i, :n], data["action"][i, :n].astype(int), bool(data["shown"][i])
        )
        people[data["who"][i]].append(seen)
    with Pool() as pool:
        per = pool.map(follow, [(args.model, hands) for hands in people.values()], chunksize=1)
    print(
        f"{len(per)} people the network has never seen: log loss of the next action (fold, check or call, bet or raise)"
    )
    print(f"{'':10}{'hands seen':>12}{'decisions':>11}{'average person':>16}{'fitted':>9}{'gain':>18}")
    for name, streets in (("preflop", (0,)), ("postflop", (1, 2, 3))):
        for begin in FIT_AT[1:]:
            rows = [
                np.array([r[2:] for r in p if r[0] == begin and r[1] in streets]).reshape(-1, 2) for p in per
            ]
            x = np.concatenate(rows)
            gain = x[:, 0] - x[:, 1]
            by_person = np.array([(r[:, 0] - r[:, 1] - gain.mean()).sum() for r in rows])
            error = 1.96 * math.sqrt((by_person**2).sum()) / len(x)
            print(
                f"{name:10}{begin:>12}{len(x):>11}{x[:, 0].mean():>16.4f}{x[:, 1].mean():>9.4f}"
                f"{gain.mean():>+10.4f} ±{error:.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    todo = parser.add_subparsers(required=True)
    p = todo.add_parser("prepare")
    p.add_argument("data")
    p.add_argument("files", nargs="+")
    p.add_argument("--test", action="store_true")
    p.set_defaults(run=prepare)
    p = todo.add_parser("train")
    p.add_argument("data")
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--dim", type=int, default=12)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch", type=int, default=1536)
    p.add_argument("--out", default=str(MODEL_FILE))
    p.set_defaults(run=train)
    p = todo.add_parser("check")
    p.add_argument("data")
    p.add_argument("--model", default=str(MODEL_FILE))
    p.set_defaults(run=check)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

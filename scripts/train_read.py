"""Train the read of :mod:`apai.modeling.trained_read` on public heads-up hands of people.

Needs torch (not a dependency of the project) and the ``.phhs`` files of docs/phase11-human-bots.md:

    python scripts/train_read.py prepare data/train PS.phhs PTY.phhs
    python scripts/train_read.py prepare data/test PS.phhs FTP.phhs ABS.phhs --test
    python scripts/train_read.py train data/train --minutes 25 --out src/apai/modeling/trained_read.npz
    python scripts/train_read.py check data/test

``prepare`` keeps one person in five out of the training data; ``--test`` prepares only those, with their hands
in order. ``check`` follows each of them hand by hand: how well does the read foretell his next action, starting
from the average person and refitted at 25, 50, 100, 200, 400 and 600 hands?

The read that starts at GTO (docs/phase14-gto-start.md) also learns from hands of our own plain GTO agent, as saved by
``gto_vs_bots.py --agent gto --save-hands``, and of made-up players with strange habits (:mod:`apai.agents.odd`):

    python scripts/train_read.py gto data/gto G3-*.hands.jsonl:100 D200-G-*.hands.jsonl:200
    python scripts/train_read.py odd data/odd --players 2800
    python scripts/train_read.py prove data/test --half-life 200
    python scripts/train_read.py train data/train --gto data/gto --odd data/odd --dim 20 --minutes 9 --out src/apai/modeling/gto_read.npz

The network learns from what an opponent sees. The chance of a hand's actions is averaged over the cards the player
could have held (only the true ones when he showed them), and the player's own vector is learned along with the
network, held to a normal distribution so that a new opponent can start at zero. The GTO agent's vector is zero itself, and only whether it
folds, calls or bets is learned from it: its few bet sizes come from its tree and would give everyone else away at once.
Our own agent and the made-up players show the network their cards; people and test players never do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.agents.odd import OddAgent
from apai.agents.trained_gto import PlayerRead
from apai.core.types import ActionKind, ActionRecord, HandHistory, Street
from apai.data.phh import read_hands
from apai.env.table import Table, TableConfig
from apai.modeling.line_state import (
    FIRST_SIZE,
    N_ACTIONS,
    N_HAND,
    N_PUBLIC,
    RUNOUTS,
    board_strength,
    preflop_features,
    walk,
    with_strength,
)
from apai.modeling.trained_read import (
    COMBOS_PER_HAND,
    GTO_MODEL_FILE,
    MODEL_FILE,
    Seen,
    TrainedRead,
    could_hold,
)

DECISIONS = 8  # per hand; the rest of a longer hand is dropped
STACKS = (40, 400)  # effective stacks used, in big blinds
FIT_AT = (0, 25, 50, 100, 200, 400, 600)
PROVE_AT = (0, 5, 10, 25, 50, 100, 200, 300, 325, 350, 400, 500)
PARTS = 12
# Folded cards are never shown, so the hands alone cannot tell who folds: against a huge bet, where nearly everyone
# folds, "strong hands fold too" explains them as well as "he had no strong hand". Training therefore charges for
# folding hands that beat more than this share of all hands, the more the closer to the nuts.
STRONG = 0.92
GTO_WEIGHT = 6  # the GTO agent has few hands beside a million of people: each counts this often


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


def add(rows: dict[str, list], h: HandHistory, steps: list, seat: int, who: str, order: int, rng) -> None:
    """One hand of one player, as the network gets it. ``steps``: the hand from :func:`walk`."""
    mine = [(s, a) for s, a in steps if s.actor == seat][:DECISIONS]
    if not mine:
        return
    cards, shown = could_hold(h, seat, rng, COMBOS_PER_HAND)
    public = np.zeros((DECISIONS, N_PUBLIC), np.float16)
    action = np.full(DECISIONS, -1, np.int8)
    legal = np.zeros((DECISIONS, N_ACTIONS), bool)
    for k, (s, a) in enumerate(mine):
        public[k], action[k], legal[k] = s.features(), a, s.legal()
        legal[k, a] = True
    strength = np.zeros((3, len(cards), 2), np.float16)
    for k in range(len(h.board) - 2):
        strength[k] = board_strength(tuple(h.board[: k + 3]), RUNOUTS)[cards]
    row = {
        "public": public,
        "action": action,
        "legal": legal,
        "cards": cards.astype(np.int16),
        "shown": shown,
    }
    for k, v in {**row, "strength": strength, "who": who, "order": order}.items():
        rows[k].append(v)


def save(path: Path, rows: dict[str, list]) -> int:
    np.savez(path, **{k: np.array(v) for k, v in rows.items()})
    return len(rows["who"])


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
            for seat in use[n]:
                add(rows, h, steps, seat, h.players[seat], n * PARTS + part, rng)
    return save(Path(out) / f"{Path(path).stem}.{part}.npz", rows)


def with_cards(h: HandHistory, seat: int) -> HandHistory:
    """The public hand, but with the cards of ``seat``: only for players of our own."""
    v = h.public_view()
    v.shown[seat] = h.hole_cards[seat]
    return v


def gto_file(job: tuple[str, str]) -> int:
    """The hands of the GTO agent in a file of ``gto_vs_bots.py --save-hands``."""
    source, out = job
    path, depth = source.rsplit(":", 1)
    rows, rng = defaultdict(list), np.random.default_rng(zlib.crc32(Path(path).name.encode()))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        h = HandHistory(
            str(d["index"]), "", None, d["players"], d["button"], 1, 2, [2 * int(depth)] * 2,
            {int(k): tuple(v) for k, v in d["hole_cards"].items()}, d["board"],
            [ActionRecord(Street(a[0]), a[1], ActionKind(a[2]), *a[3:]) for a in d["actions"]],
            {int(k): tuple(v) for k, v in d["shown"].items()},
        )  # fmt: skip
        seat = h.players.index("gto")
        v = with_cards(h, seat)
        add(rows, v, list(walk(v)), seat, "gto", d["index"], rng)
    return save(Path(out) / f"{Path(path).name}.npz", rows)


def gto(args: argparse.Namespace) -> None:
    Path(args.data).mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        print(
            "hands of the GTO agent:",
            sum(pool.imap_unordered(gto_file, [(f, args.data) for f in args.files])),
        )


def odd_part(job: tuple[int, int, int, str]) -> int:
    """``players`` made-up players, playing each other."""
    part, players, hands, out = job
    rng, rows = np.random.default_rng(part), defaultdict(list)
    first = 100_000 + part * players  # away from the numbers of the bots used in tests
    bots = [OddAgent(first + k, seed=first + k, base="gto" if k % 2 else "people") for k in range(players)]
    for n in range(hands):
        for a, b in rng.permutation(players).reshape(-1, 2):
            depth = 100 if rng.random() < 0.5 else int(np.clip(100 * np.exp(rng.normal(0, 0.35)), *STACKS))
            table = Table(TableConfig(n_players=2, starting_stack=2 * depth))
            h = table.play_hand([bots[a], bots[b]], deck_seed=int(rng.integers(1 << 40)), button=n % 2)
            for seat, k in enumerate((a, b)):
                v = with_cards(h, seat)
                add(rows, v, list(walk(v)), seat, bots[k].name, n, rng)
    return save(Path(out) / f"odd.{part}.npz", rows)


def odd(args: argparse.Namespace) -> None:
    Path(args.data).mkdir(parents=True, exist_ok=True)
    jobs = [(k, 100, args.hands, args.data) for k in range(args.players // 100)]
    with Pool() as pool:
        print("hands of made-up players:", sum(pool.imap_unordered(odd_part, jobs)))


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

    parts = [load(args.data)] + [load(f) for f in (args.gto, args.odd) if f]
    group = np.repeat(np.arange(len(parts)), [len(p["action"]) for p in parts])
    data = {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}
    ours = group == 1 if args.gto else np.zeros(len(group), bool)
    n = len(group)
    _, first, who, count = np.unique(data["who"], return_index=True, return_inverse=True, return_counts=True)
    print(f"{n} hands of {len(count)} players", flush=True)
    torch.manual_seed(0)
    public, action, legal, cards, strength, shown = (
        torch.tensor(data[k]) for k in ("public", "action", "legal", "cards", "strength", "shown")
    )
    who, share = torch.tensor(who), torch.tensor(1 / count, dtype=torch.float32)
    group, ours = torch.tensor(group), torch.tensor(ours)
    kind = group[torch.tensor(first)]  # of each player
    preflop = torch.tensor(preflop_features())
    dim, hidden = args.dim, args.hidden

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
    # the middle of each group of players; with GTO at zero, people and made-up players sit around a place of their own
    middle = nn.Parameter(torch.zeros(3, dim), requires_grad=bool(args.gto))
    silu = nn.functional.silu

    def vectors(rows: torch.Tensor) -> torch.Tensor:
        return (players(who[rows]) + middle[group[rows]]) * ~ours[rows, None]

    def evidence(rows: torch.Tensor, z: torch.Tensor, some: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Log chance of the actions of these hands, averaged over the cards that could be behind them (``some`` of
        them); how often a player folds the very best hands after the flop (see ``STRONG``), except players whose cards we
        know; and minus the log chance of the sizes of the bets, given that he bet."""
        act, held = action[rows], cards[rows][:, some]
        hand, k = torch.nonzero(act >= 0, as_tuple=True)
        now, did, his = public[rows][hand, k].float(), act[hand, k].long(), ours[rows][hand]
        street = now[:, :4].argmax(1)
        s = strength[rows][:, :, some][hand, (street - 1).clamp(min=0)].float()
        mean, spread = s[..., 0], s[..., 1]
        rest = torch.stack([mean, spread, mean**2, -torch.log(1.02 - mean) / 4], -1)
        x_hand = torch.cat([preflop[held[hand].long()], rest * (street > 0)[:, None, None]], -1)
        x = torch.cat([now, z[hand]], 1)
        y = silu(net["a"](x)[:, None] + net["b"](x_hand) * (1 + net["g"](x))[:, None])
        out = net["d"](silu(net["c"](y)) + y)
        out = out.masked_fill(~legal[rows][hand, k][:, None], -1e9).log_softmax(-1)
        mine = out.gather(-1, did[:, None, None].expand(-1, len(some), 1))[..., 0]
        bets = did >= FIRST_SIZE
        any_size = out[..., FIRST_SIZE:].logsumexp(-1)
        sizes = (any_size - mine)[bets].mean()
        mine = torch.where((his & bets)[:, None], any_size, mine)  # of GTO, only whether it bets
        total = torch.zeros(len(rows), len(some)).index_add(0, hand, mine)
        best = ((mean - STRONG) / (1 - STRONG)).clamp(min=0) * ((street > 0) & (group[rows][hand] == 0))[
            :, None
        ]
        folds = (best * out[..., 0].exp()).sum(1) / best.sum(1).clamp(min=1e-3)
        chance = torch.where(shown[rows], total[:, 0], total.logsumexp(1) - math.log(len(some)))
        return chance, folds.sum() / len(rows), sizes

    order = torch.tensor(np.random.default_rng(0).permutation(n))
    people = order[group[order] == 0]
    test, rest = people[:20_000], torch.cat([people[20_000:], order[group[order] > 0]])
    rest = torch.cat([rest] + [torch.nonzero(ours)[:, 0]] * (GTO_WEIGHT - 1))
    groups = [
        {"params": net.parameters(), "lr": 3e-3},
        {"params": [*players.parameters(), middle], "lr": 3e-2},
    ]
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
            # one of every three neighbours in strength; the first stands for his own cards if he showed them
            some = torch.arange(0, COMBOS_PER_HAND, 3) + torch.randint(0, 3, (COMBOS_PER_HAND // 3,))
            some[0] = 0
            prior = 0.5 * (players(who[rows]) ** 2).sum(1) * share[who[rows]] * ~ours[rows]
            chance, folds, _ = evidence(rows, vectors(rows), some)
            loss = (prior - chance).mean() + folds
            if args.gto:  # a GTO player bets the sizes that people bet
                few = rows[~ours[rows]][:384]
                loss = loss + 0.25 * evidence(few, torch.zeros(len(few), dim), some[::4])[2]
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 500 == 0:
                print(
                    f"step {step} epoch {step * args.batch / len(rest):.1f} loss {loss.item():.4f}",
                    flush=True,
                )
    every = torch.arange(COMBOS_PER_HAND)
    with torch.no_grad():
        chance = torch.cat([evidence(r, vectors(r), every)[0] for r in test.split(2000)]).mean().item()
        print("unseen hands of people, log chance:", chance)
        z = players.weight + middle[kind]
    weights = {k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()}
    if args.gto:  # how far players are from GTO, each group counting the same
        kinds = [z[kind == k].numpy() for k in (0, 2) if (kind == k).any()]
        weights["prior"] = np.linalg.inv(sum(x.T @ x / len(x) for x in kinds) / len(kinds)).astype(np.float32)
    np.savez_compressed(args.out, **weights)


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
    belief, rows, begun = model.start, [], 0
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


def opponents(folder: str) -> dict[str, list[Seen]]:
    """Every player of a prepared folder and his hands in order."""
    data = load(folder)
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
    return people


def check(args: argparse.Namespace) -> None:
    people = opponents(args.data)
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


def prove_one(job: tuple[str, list[Seen], int | None]) -> np.ndarray:
    """(whole hand or after the flop, GTO's log chance / the read's / that of both by the proof / proof, hands)"""
    path, hands, half_life = job
    model = TrainedRead.load(path)
    read, out = PlayerRead("him", model, half_life), np.zeros((2, 4, len(hands)))
    begin = 0
    for end, _hand in enumerate(hands, 1):
        read.hands = end
        if end == len(hands) or read.due():
            new = hands[begin:end]
            for k, z in enumerate((model.start.z, read.z)):
                out[:, k, begin:end] = model.line_chances(new, z)
            out[:, 3, begin:end] = np.array(read.proof)[:, None]
            read.take_in(new)
            begin = end
    gto, his, _, proof = out.transpose(1, 0, 2)
    out[:, 2] = np.log(proof * np.exp(his) + (1 - proof) * np.exp(gto))
    return out


def prove(args: argparse.Namespace) -> None:
    people = opponents(args.data)
    names = [people[k] for k in sorted(people)]
    if args.then:  # each of them turns into someone else
        others = opponents(args.then)
        names = [
            a[: args.change] + others[k][: args.change] for a, k in zip(names, sorted(others), strict=False)
        ]
    names = names[: args.most]
    with Pool() as pool:
        per = pool.map(prove_one, [(args.model, x[:600], args.half_life) for x in names], chunksize=1)
    print(
        f"{len(per)} players; how much better than GTO their play is explained per hand, by the read and by the read as"
    )
    print("far as it is trusted, and how far that is (0 to 1)")
    print(f"{'hands seen':>12}{'whole hands':>26}{'after the flop':>28}")
    for begin, end in zip(PROVE_AT, (*PROVE_AT[1:], 600), strict=True):
        x = [p[:, :, begin:end] for p in per if p.shape[2] > begin]
        if x:
            gto, his, both, proof = np.concatenate(x, axis=2).mean(axis=2).T
            cells = [f"{his[k] - gto[k]:+10.3f}{both[k] - gto[k]:+8.3f}{proof[k]:6.2f}" for k in (0, 1)]
            print(f"{begin:>12}  " + "    ".join(cells))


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
    p = todo.add_parser("gto")
    p.add_argument("data")
    p.add_argument(
        "files", nargs="+", metavar="FILE:DEPTH", help="saved hands and their stacks in big blinds"
    )
    p.set_defaults(run=gto)
    p = todo.add_parser("odd")
    p.add_argument("data")
    p.add_argument("--players", type=int, default=2800)
    p.add_argument("--hands", type=int, default=150, help="of each player")
    p.set_defaults(run=odd)
    p = todo.add_parser("train")
    p.add_argument("data")
    p.add_argument("--gto", help="folder of `gto`: train the read that starts at GTO")
    p.add_argument("--odd", help="folder of `odd`: with --gto, made-up players too")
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
    p = todo.add_parser("prove")
    p.add_argument("data")
    p.add_argument("--model", default=str(GTO_MODEL_FILE))
    p.add_argument("--half-life", type=int)
    p.add_argument("--then", help="folder of players the first ones turn into")
    p.add_argument("--change", type=int, default=300, help="with --then: after this many hands")
    p.add_argument("--most", type=int, default=24, help="players")
    p.set_defaults(run=prove)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""The turn value network and the flop solver that uses it, for three players.

The same idea as :mod:`apai.solvers.value_net` (ReBeL's): CFR on the flop betting only, and a
network that says what every hand is worth at the start of the turn. Flops that end three-handed
are valued by :class:`MultiTurnNet`; when one player has folded, the heads-up network takes over.
Values assume the turn and river of ``FLOP_TREE``. Record: docs/phase10-value-net.md.

Players are in postflop order. Cards shared with our own hand are removed exactly; how many
pairs of opponents' hands share a card is worked out once per state, as in ``multiway_cfr``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from apai.solvers.multiway_cfr import Shape
from apai.solvers.value_net import (
    COMBOS,
    EQ_BASIS,
    FEATURES,
    HAS,
    HIST,
    FlopBoard,
    TurnNet,
    eq_cells,
    eq_curve,
    eq_histogram,
    zero_sum,
)

NP = 3


def others(x: torch.Tensor, k: int) -> torch.Tensor:
    """``x`` ([..., 3, hand]) of the ``k``-th next player, seen from every player."""
    return x.roll(-k, -2)


def dealt(reach: torch.Tensor, left: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
    """[..., 3, hand] weight of the opponents' pairs of hands that go with each hand. ``left``:
    each range's weight next to every hand, ``has``: [hand, 52] the cards of the hands."""
    q, r = others(reach, 1), others(reach, 2)
    card = reach @ has
    clash = (others(card, 1) * others(card, 2)).sum(-1) - (q * r).sum(-1)
    apart = (1 - clash / (q.sum(-1) * r.sum(-1)).clamp_min(1e-12)).clamp_min(0)
    return others(left, 1) * others(left, 2) * apart[..., None]


class MultiTurnNet(nn.Module):
    """Value of every hand of three players, in pots, at the start of the turn.

    As in :class:`~apai.solvers.value_net.TurnNet`: a base value plus a sum of learned functions of
    the hand whose weights come from the public state. The base is the product of the hand's
    equities against each opponent alone; curves over that product and over both equities
    correct it."""

    def __init__(self, k: int = 128, width: int = 512, depth: int = 3):
        super().__init__()
        self.config = {"k": k, "width": width, "depth": depth}
        self.k = k
        self.hand = nn.Sequential(
            nn.Linear(FEATURES, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 2 * k)
        )
        layers: list[nn.Module] = []
        size = NP * (k + 3 * EQ_BASIS) + 2 + 3
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.GELU()]
            size = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(width, NP * (k + 3 * EQ_BASIS))
        with torch.no_grad():
            self.out.weight *= 0.05
            self.out.bias *= 0

    def embed(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.hand(features)
        return x[..., : self.k], x[..., self.k :]

    def evaluate(
        self,
        pool: torch.Tensor,  # [b, hand, k] from embed
        func: torch.Tensor,  # [b, hand, k]
        weight: torch.Tensor,  # [b, leaf, 3, hand] ranges, each summing to 1
        eq: torch.Tensor,  # [b, leaf, 2, 3, hand] equity against the next player, the one after
        spr: torch.Tensor,  # [b, leaf]
        texture: torch.Tensor,  # [b, 3]
    ) -> torch.Tensor:  # [b, leaf, 3, hand]
        base = eq[:, :, 0] * eq[:, :, 1]
        cells = [eq_cells(x) for x in (base, eq[:, :, 0], eq[:, :, 1])]
        b, leaf = weight.shape[:2]
        pooled = (weight.flatten(1, 2) @ pool).unflatten(1, (leaf, NP))
        seen = torch.cat([pooled, *(eq_histogram(weight, c) for c in cells)], -1)
        x = [seen.flatten(-2), TurnNet.state(spr), texture[:, None].expand(b, leaf, -1)]
        c = self.out(self.body(torch.cat(x, -1))).unflatten(-1, (NP, -1))
        value = base + (c[..., : self.k].flatten(1, 2) @ func.transpose(1, 2)).view(base.shape)
        for j, cell in enumerate(cells):
            at = self.k + j * EQ_BASIS
            value = value + eq_curve(c[..., at : at + EQ_BASIS], cell)
        return value

    def forward(self, features, weight, eq, spr) -> torch.Tensor:
        """One state per board: ``features`` [b, hand, FEATURES], ``weight`` [b, 3, hand],
        ``eq`` [b, 2, 3, hand], ``spr`` [b] -> [b, 3, hand]."""
        pool, func = self.embed(features)
        texture = features[:, :, HIST + 7 :].amax(1)
        return self.evaluate(pool, func, weight[:, None], eq[:, None], spr[:, None], texture)[:, 0]


def share_pot(value: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """Shift the three players' values ([..., 3, hand]) equally so that they add up to the pot."""
    share = mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)
    return value - ((value * share).sum((-1, -2), keepdim=True) - 1) / NP


# ------------------------------------------------------------------ the flop, solved to the turn
class Node:
    def __init__(self, kind, put, live, player=-1):
        self.kind, self.put, self.live, self.player = kind, put, live, player
        self.names: list[str] = []
        self.children: list[int] = []


def flop_tree(pot: float, stack: float, shape: Shape) -> list[Node]:
    """The flop betting as :class:`~apai.solvers.multiway_cfr.MultiwayCfr` builds it, same order."""
    nodes: list[Node] = []

    def add(put, live, todo, raises) -> int:
        at, top = len(nodes), max(put)
        if sum(live) == 1 or not todo:
            nodes.append(Node("fold" if sum(live) == 1 else "leaf", put, live))
            return at
        p, rest = todo[0], todo[1:]
        n = Node("action", put, live, p)
        nodes.append(n)

        def child(name, to, new_live=live, new_todo=rest, r=raises):
            new = tuple(to if j == p else x for j, x in enumerate(put))
            n.names.append(name)
            n.children.append(add(new, new_live, new_todo, r))

        if top > put[p]:
            child("fold", put[p], tuple(a and j != p for j, a in enumerate(live)))
        child("call" if top > put[p] else "check", top)
        if top < stack and (top == 0 or raises < shape.max_raises):
            after_call = pot + sum(put) + top - put[p]
            for s in sorted(shape.raises[0] if top else shape.bets[0]):
                to = top + after_call * s / 100
                if to >= shape.allin_threshold * stack:
                    raise ValueError("an all-in on the flop: use the full solver")
                again = [(p + k) % NP for k in range(1, NP) if live[(p + k) % NP]]
                child("raise" if top else "bet", to, live, again, raises + (top > 0))
        return at

    add((0.0,) * NP, (True,) * NP, list(range(NP)), 0)
    return nodes


class MultiFlopNetSolve:
    """Discounted CFR on a three-way flop's betting. ``net``: :class:`MultiTurnNet` for the turns
    three players see (None: checked down), ``pair_net``: the heads-up network for the rest."""

    def __init__(
        self, board: FlopBoard, ranges: np.ndarray, pot: float, stack: float, net: MultiTurnNet | None,
        pair_net: TurnNet | None, shape: Shape | None = None, bonus: dict[tuple[int, int], float] | None = None,
    ) -> None:  # fmt: skip
        """``bonus``: chips a player gets for an action, (node, action) -> chips (training ranges
        for lines an equilibrium hardly takes)."""
        self.b, self.net, self.pair_net, self.pot, self.stack = board, net, pair_net, pot, stack
        self.bonus = bonus or {}
        self.nodes = flop_tree(pot, stack, shape or Shape())
        dev = board.device
        self.has = torch.from_numpy(HAS[board.live]).to(dev)
        self.range = torch.from_numpy(np.asarray(ranges)[:, board.live]).float().to(dev)
        leaves = [i for i, n in enumerate(self.nodes) if n.kind == "leaf"]
        self.three = [i for i in leaves if all(self.nodes[i].live)]
        self.pairs = [i for i in leaves if not all(self.nodes[i].live)]
        self.pair_seats = torch.tensor(
            [[p for p in range(NP) if self.nodes[i].live[p]] for i in self.pairs], device=dev
        )
        acts = {i: len(n.names) for i, n in enumerate(self.nodes) if n.kind == "action"}
        h = len(board.live)
        self.regret = {i: torch.zeros(a, h, device=dev) for i, a in acts.items()}
        self.total = {i: torch.zeros(a, h, device=dev) for i, a in acts.items()}
        self.iterations = 0
        self.p_turn = 1 / (len(board.turns) - 2 * NP)  # turn cards that miss all three hands
        with torch.no_grad():
            self.texture = board.features[:, :, HIST + 7 :].amax(1)
            self.embedded = [n.embed(board.features) if n is not None else None for n in (net, pair_net)]
        # the ranges at the last iteration: [turn, three-way leaf, 3, hand], and with one player gone
        self.last_reach: torch.Tensor | None = None
        self.last_pairs: torch.Tensor | None = None

    def _money(self, leaves: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pot, chips put in ([leaf, 3]) and stack-to-pot ratio."""
        put = torch.tensor([self.nodes[i].put for i in leaves], device=self.range.device)
        pot = self.pot + put.sum(1)
        return pot, put, (self.stack - put.amax(1)) / pot

    def _against(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For every hand and range ([turn, x, hand]): the range's hands left next to it, and the
        share of the pot it wins against them when checked down (times that)."""
        b = self.b
        return (r @ b.compat) * b.on_turn[:, None], r @ b.equity.transpose(1, 2)

    def leaf_values(self, reach: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """Counterfactual values in chips, [3, hand] per leaf."""
        out = {}
        on = self.b.on_turn[:, None, None]  # [turn, 1, 1, hand]
        turns = len(on)
        if self.three:
            pot, put, spr = self._money(self.three)
            r = torch.stack([reach[i] for i in self.three])[None] * on  # [turn, leaf, 3, hand]
            self.last_reach = r
            left, won = (x.view_as(r) for x in self._against(r.flatten(1, 2)))
            one = won / left.clamp_min(1e-9)  # equity of any hand against each range
            eq = torch.stack([others(one, 1), others(one, 2)], 2)
            mass = dealt(r, left, self.has)
            if self.net is None:
                value = eq[:, :, 0] * eq[:, :, 1]
            else:
                w = r / r.sum(-1, keepdim=True).clamp_min(1e-9)
                value = self.net.evaluate(*self.embedded[0], w, eq, spr.expand(turns, -1), self.texture)
            value = share_pot(value, r * mass)
            chips = value * pot[None, :, None, None] - put[None, :, :, None]
            for k, v in enumerate((chips * mass).sum(0) * self.p_turn):
                out[self.three[k]] = v
        if self.pairs:
            pot, put, spr = self._money(self.pairs)
            full = torch.stack([reach[i] for i in self.pairs])[None] * on
            self.last_pairs = full
            left_all = (full.flatten(1, 2) @ self.b.compat).view_as(full) * on
            mass = dealt(full, left_all, self.has)
            seats = self.pair_seats[None, :, :, None].expand(turns, -1, -1, full.shape[-1])
            r = full.gather(2, seats)  # [turn, leaf, 2, hand]
            other = r.flip(2)
            left = left_all.gather(2, seats).flip(2)
            won = (other.flatten(1, 2) @ self.b.equity.transpose(1, 2)).view_as(r)
            eq = won / left.clamp_min(1e-9)
            value = eq
            if self.pair_net is not None:
                pool, func = self.embedded[1]
                w = r / r.sum(-1, keepdim=True).clamp_min(1e-9)
                cells = eq_cells(eq)
                seen = torch.cat(
                    [(w.flatten(1, 2) @ pool).unflatten(1, r.shape[1:3]), eq_histogram(w, cells)], -1
                )
                texture = self.texture[:, None].expand(-1, len(self.pairs), -1)
                c = self.pair_net.head(seen, spr.expand(turns, -1), texture)
                value = eq + self.pair_net.correction(func, c, cells)
            value = zero_sum(value, r * mass.gather(2, seats))
            for k, i in enumerate(self.pairs):
                chips = -put[k][None, :, None].expand_as(mass[:, k]).clone()  # [turn, 3, hand]
                chips[:, self.pair_seats[k]] += value[:, k] * pot[k]
                out[i] = (chips * mass[:, k]).sum(0) * self.p_turn
        return out

    # ------------------------------------------------------------------ CFR
    def _current(self, i: int) -> torch.Tensor:
        pos = self.regret[i].clamp_min(0)
        tot = pos.sum(0)
        return torch.where(tot > 0, pos / tot.clamp_min(1e-12), 1 / len(pos))

    @torch.no_grad()
    def sweep(self, strategy) -> tuple[dict, dict]:
        """Reaches and counterfactual values at every node; (i, "actions") holds the acting
        player's value of every action."""
        reach = {0: self.range}
        sigma, value = {}, {}
        for i, n in enumerate(self.nodes):  # parents come before their children
            if n.kind == "action":
                sigma[i] = strategy(i)
                for a, c in enumerate(n.children):
                    r = reach[i].clone()
                    r[n.player] *= sigma[i][a]
                    reach[c] = r
        value.update(self.leaf_values(reach))
        for i in reversed(range(len(self.nodes))):
            n = self.nodes[i]
            if n.kind == "action":
                v = torch.stack([value[c] for c in n.children])  # [action, 3, hand]
                for a in range(len(n.children)):
                    if (i, a) in self.bonus:
                        v[a, n.player] += self.bonus[i, a] * self._mass(reach[i])[n.player]
                out = v.sum(0)
                out[n.player] = (v[:, n.player] * sigma[i]).sum(0)
                value[i], value[i, "actions"] = out, v[:, n.player]
            elif n.kind == "fold":
                gain = torch.tensor([-x for x in n.put], device=self.range.device)
                gain[n.live.index(True)] += self.pot + sum(n.put)
                value[i] = self._mass(reach[i]) * gain[:, None]
        return reach, value

    def _mass(self, reach: torch.Tensor) -> torch.Tensor:
        return dealt(reach, reach @ self.b.compat, self.has)

    @torch.no_grad()
    def run(self, iterations: int, alpha: float = 1.5, gamma: float = 2.0) -> MultiFlopNetSolve:
        for _ in range(iterations):
            self.iterations += 1
            t = self.iterations
            reach, value = self.sweep(self._current)
            for i, reg in self.regret.items():
                p = self.nodes[i].player
                sigma = self._current(i)
                ta = (t - 1) ** alpha
                reg *= torch.where(reg > 0, ta / (ta + 1), 0.5)
                self.total[i] = self.total[i] * ((t - 1) / t) ** gamma + sigma * reach[i][p]
                reg += value[i, "actions"] - value[i][p]
        return self

    def average(self, i: int) -> torch.Tensor:
        s = self.total[i]
        tot = s.sum(0)
        return torch.where(tot > 0, s / tot.clamp_min(1e-30), 1 / len(s))

    def strategy(self, i: int) -> dict[str, list[float]]:
        """Average strategy at a decision, per combo of the acting player's range."""
        s = self.average(i).T.cpu().numpy()
        inside = self.range[self.nodes[i].player].cpu().numpy() > 0
        return {COMBOS[self.b.live[j]]: [float(x) for x in s[j]] for j in np.flatnonzero(inside)}


def load_multi(path: str, device: str = "cpu") -> MultiTurnNet:
    d = torch.load(path, map_location=device, weights_only=True)
    net = MultiTurnNet(**d["config"])
    net.load_state_dict(d["state"])
    return net.to(device).eval()

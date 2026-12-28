"""A value network for the turn, and a flop solver that stops at the turn (ReBeL's idea).

ReBeL (Brown et al. 2020, https://github.com/facebookresearch/rebel, Apache-2.0) solves only
the next few moves and asks a neural network what every hand is worth from there on. The input
is the public state: board, pot, stacks and both players' whole ranges. The released code plays
Liar's Dice only, so nothing of it is copied here; this module applies the idea to a heads-up
hold'em flop:

* :class:`TurnNet` estimates, for every hand of both players, its value in pots at the start of
  the turn, given the two ranges and the stack-to-pot ratio;
* :class:`FlopNetSolve` runs CFR on the flop betting only. Every way the flop can end is followed
  by the 49 turn cards, each valued by the network, so nothing past the flop is in the tree.

The network learns from turns solved to the river by GTOpen (``scripts/value_net.py``).

Hands are the 1326 combos in the order of :data:`COMBOS`. Cards are numbered as GTOpen does:
rank * 4 + suit, suits in the order c d h s.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover
    raise ImportError('the value network needs PyTorch: pip install -e ".[valuenet]"') from e

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARDS = [r + s for r in RANKS for s in SUITS]
CARD_INDEX = {c: i for i, c in enumerate(CARDS)}
HOLE = np.array(list(itertools.combinations(range(52), 2)))  # [1326, 2], low card first
COMBOS = [CARDS[b] + CARDS[a] for a, b in HOLE]
COMBO_INDEX = {frozenset((CARDS[a], CARDS[b])): i for i, (a, b) in enumerate(HOLE)}
N = len(HOLE)
HAS = np.zeros((N, 52), np.float32)  # HAS[i, c]: combo i holds card c
HAS[np.arange(N), HOLE[:, 0]] = HAS[np.arange(N), HOLE[:, 1]] = 1
COMPAT = (HAS @ HAS.T == 0).astype(np.float32)  # combos that can be dealt together


def combo_id(combo: str) -> int:
    return COMBO_INDEX[frozenset((combo[:2], combo[2:]))]


# ------------------------------------------------------------------ hand evaluation
def _tables() -> tuple[np.ndarray, list[np.ndarray]]:
    """Over 13-bit rank sets: height of the best straight (0: none), and the top n ranks kept."""
    straight = np.zeros(8192, np.int32)
    top = [np.zeros(8192, np.int32) for _ in range(6)]
    for m in range(8192):
        wheel = (m << 1) | (m >> 12)  # ace also low
        for hi in range(9, -1, -1):
            if (wheel >> hi) & 31 == 31:
                straight[m] = hi + 1
                break
        bits = [b for b in range(12, -1, -1) if m >> b & 1]
        for n in range(1, 6):
            top[n][m] = sum(1 << b for b in bits[:n])
    return straight, top


_STRAIGHT, _TOP = _tables()
_HR, _HS = HOLE // 4, HOLE % 4


def hand_scores(boards: np.ndarray) -> np.ndarray:
    """[board, combo] strength on complete 5-card boards; higher wins, equal ties, -1: blocked."""
    b = len(boards)
    m = [np.zeros((b, 1), np.int32) for _ in range(4)]  # rank sets held at least 1, 2, 3, 4 times
    suit = np.zeros((b, 4), np.int32)

    def add(m, bit):
        return [m[0] | bit, m[1] | (m[0] & bit), m[2] | (m[1] & bit), m[3] | (m[2] & bit)]

    for k in range(boards.shape[1]):
        bit = np.int32(1) << (boards[:, k] // 4).astype(np.int32)
        m = add(m, bit[:, None])
        suit[np.arange(b), boards[:, k] % 4] |= bit
    n_suit = np.stack([(boards % 4 == s).sum(1) for s in range(4)], 1)
    for k in range(2):
        m = add(m, (np.int32(1) << _HR[:, k].astype(np.int32))[None])
    m1, m2, m3, m4 = m
    t = _TOP
    pair2 = t[2][m2]
    out = t[5][m1]
    out = np.where(m2 > 0, 1 << 26 | m2 << 13 | t[3][m1 & ~m2], out)
    out = np.where(m2 != t[1][m2], 2 << 26 | pair2 << 13 | t[1][m1 & ~pair2], out)
    trip = t[1][m3]
    out = np.where(m3 > 0, 3 << 26 | trip << 13 | t[2][m1 & ~trip], out)
    out = np.where(_STRAIGHT[m1] > 0, 4 << 26 | _STRAIGHT[m1], out)
    rows = np.flatnonzero(n_suit.max(1) >= 3)  # a flush needs three on the board
    fl = np.zeros_like(out)
    if len(rows):
        s = n_suit[rows].argmax(1)
        held = suit[rows, s][:, None]
        extra = sum((_HS[:, k] == s[:, None]) * (np.int32(1) << _HR[:, k].astype(np.int32)) for k in (0, 1))
        count = n_suit[rows, s][:, None] + (_HS[:, 0] == s[:, None]) + (_HS[:, 1] == s[:, None])
        fl[rows] = np.where(count >= 5, held | extra, 0)
    out = np.where(fl > 0, 5 << 26 | t[5][fl], out)
    rest = m2 & ~trip
    out = np.where((m3 > 0) & (rest > 0), 6 << 26 | trip << 13 | t[1][rest], out)
    out = np.where(m4 > 0, 7 << 26 | m4 << 13 | t[1][m1 & ~m4], out)
    out = np.where(_STRAIGHT[fl] > 0, 8 << 26 | _STRAIGHT[fl], out)
    on_board = np.zeros((b, 52), np.float32)
    on_board[np.arange(b)[:, None], boards] = 1
    return np.where(on_board @ HAS.T > 0, -1, out).astype(np.int32)


def percentiles(scores: np.ndarray) -> np.ndarray:
    """[board, combo] share of all possible hands a combo beats (ties half); nan where blocked."""
    out = np.full(scores.shape, np.nan, np.float32)
    for r, row in enumerate(scores):
        s = np.sort(row[row >= 0])
        lo, hi = np.searchsorted(s, row, "left"), np.searchsorted(s, row, "right")
        out[r] = np.where(row >= 0, (lo + hi) / (2 * len(s)), np.nan)
    return out


# ------------------------------------------------------------------ what the network sees
HIST = 20  # bins of river strength
FEATURES = HIST + 10


def turn_features(board: list[int], scores: np.ndarray | None = None) -> np.ndarray:
    """[1326, FEATURES] in 0..1: what a hand can become on this 4-card board, whoever holds
    what. ``scores``: :func:`hand_scores` of the 48 rivers, if at hand."""
    if scores is None:
        rivers = [c for c in range(52) if c not in board]
        scores = hand_scores(np.array([[*board, r] for r in rivers]))
    pct = percentiles(scores)
    live = ~np.isnan(pct)
    n = np.maximum(live.sum(0), 1)
    x = np.nan_to_num(pct)
    f = np.zeros((N, FEATURES), np.float32)
    pos = x * HIST - 0.5  # every river's strength shared between its two nearest bins
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    for k, w in ((lo, 1 - frac), (lo + 1, frac)):
        np.add.at(f, (np.broadcast_to(np.arange(N), x.shape), np.clip(k, 0, HIST - 1)), w * live)
    f[:, :HIST] /= n[:, None]
    mean = x.sum(0) / n
    f[:, HIST] = mean
    f[:, HIST + 1] = 2 * np.sqrt(np.maximum((x**2 * live).sum(0) / n - mean**2, 0))
    f[:, HIST + 2 : HIST + 4] = _HR[:, ::-1] / 12
    ranks, suits = np.array(board) // 4, np.array(board) % 4
    f[:, HIST + 4] = (_HR[:, :1] == ranks).any(1) + 0.0
    f[:, HIST + 5] = (_HR[:, 1:] == ranks).any(1) + 0.0
    main = np.bincount(suits, minlength=4).argmax()
    f[:, HIST + 6] = (_HS == main).sum(1) / 2
    f[:, HIST + 7] = np.bincount(suits, minlength=4).max() / 4
    f[:, HIST + 8] = (4 - len(set(ranks.tolist()))) / 3
    f[:, HIST + 9] = ranks.mean() / 12
    f[~live.any(0)] = 0
    return f


# ------------------------------------------------------------------ network
EQ_BASIS = 24


def eq_cells(eq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Equities as a point between two of EQ_BASIS even steps: (lower step, share of the upper)."""
    x = eq.clamp(0, 1) * (EQ_BASIS - 1)
    lo = x.detach().long().clamp_max(EQ_BASIS - 2)
    return lo, x - lo


def eq_histogram(weight: torch.Tensor, cells) -> torch.Tensor:
    """[..., hand] weights summed per equity step -> [..., EQ_BASIS]."""
    lo, up = cells
    out = weight.new_zeros(*weight.shape[:-1], EQ_BASIS)
    return out.scatter_add(-1, lo, weight * (1 - up)).scatter_add(-1, lo + 1, weight * up)


def eq_curve(height: torch.Tensor, cells) -> torch.Tensor:
    """The curve through ``height`` ([..., EQ_BASIS]) read off at every hand's equity."""
    lo, up = cells
    return height.gather(-1, lo) * (1 - up) + height.gather(-1, lo + 1) * up


class TurnNet(nn.Module):
    """Value of every hand, in pots, at the start of the turn.

    A hand's value is its checked-down equity plus a correction. The correction is a sum of
    learned functions of the hand (from :func:`turn_features`) and of its equity, whose weights
    come from the public state: both ranges, summarized by the same hand functions, the board
    and the stack-to-pot ratio. The hand functions are computed once per board; an evaluation
    is then two matrix products and a small MLP, which is what makes the solver fast."""

    def __init__(self, k: int = 128, width: int = 512, depth: int = 3, mix: int = 0):
        """``mix`` > 0 adds a small network per hand on top of the sums: ``mix`` numbers that depend
        on the hand, its equity and the public state together."""
        super().__init__()
        self.config = {"k": k, "width": width, "depth": depth, "mix": mix}
        self.hand = nn.Sequential(
            nn.Linear(FEATURES, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 2 * k + mix)
        )
        layers: list[nn.Module] = []
        size = 2 * (k + EQ_BASIS) + 2 + 3
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.GELU()]
            size = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(width, 2 * (k + EQ_BASIS + 2 * mix))
        with torch.no_grad():
            self.out.weight *= 0.05
            self.out.bias *= 0
        self.k, self.mix = k, mix
        if mix:
            self.eq_table = nn.Parameter(torch.randn(EQ_BASIS, mix) * 0.3)
            self.per_hand = nn.Sequential(nn.GELU(), nn.Linear(mix, mix), nn.GELU(), nn.Linear(mix, 1))

    def embed(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(what a hand adds to its range's summary, the hand functions of the correction)."""
        x = self.hand(features)
        return x[..., : self.k], x[..., self.k :]

    @staticmethod
    def state(spr: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.log(spr) / 3, 1 / (1 + spr)], -1)

    def head(
        self,
        pooled: torch.Tensor,  # [..., 2, k + EQ_BASIS] both ranges' summaries
        spr: torch.Tensor,  # [...]
        texture: torch.Tensor,  # [..., 3] the board features
    ) -> torch.Tensor:
        x = torch.cat([pooled.flatten(-2), self.state(spr), texture], -1)
        return self.out(self.body(x)).unflatten(-1, (2, -1))

    def correction(self, func: torch.Tensor, c: torch.Tensor, cells) -> torch.Tensor:
        """What to add to the checked-down equity. ``func``: [batch, hand, functions] from
        :meth:`embed`, ``c``: [batch, ..., 2, weights] from :meth:`head`; -> [batch, ..., 2, hand]."""
        k, shape = self.k, cells[0].shape
        fix = (c[..., :k].flatten(1, -2) @ func[..., :k].transpose(1, 2)).view(shape)
        fix = fix + eq_curve(c[..., k : k + EQ_BASIS], cells)
        if self.mix:
            lo, up = cells
            gate, shift = c[..., None, k + EQ_BASIS :].chunk(2, -1)
            at_eq = torch.lerp(self.eq_table[lo], self.eq_table[lo + 1], up[..., None])
            own = func[..., k:].view(shape[0], *[1] * (len(shape) - 2), shape[-1], self.mix)
            fix = fix + self.per_hand((1 + gate) * (own + at_eq) + shift).squeeze(-1)
        return fix

    def forward(
        self,
        features: torch.Tensor,  # [b, hand, FEATURES]
        weight: torch.Tensor,  # [b, 2, hand] each range, summing to 1
        eq: torch.Tensor,  # [b, 2, hand] equity against the other range
        spr: torch.Tensor,
    ) -> torch.Tensor:  # [b, 2, hand]
        pool, func = self.embed(features)
        cells = eq_cells(eq)
        pooled = torch.cat([weight @ pool, eq_histogram(weight, cells)], -1)
        c = self.head(pooled, spr, features[:, :, HIST + 7 :].amax(1))
        return eq + self.correction(func, c, cells)


def zero_sum(value: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """Shift both players' values ([..., 2, hand]) equally so that they add up to the pot.
    ``mass``: how often each hand is dealt together with a hand of the other range."""
    share = mass / mass.sum((-1, -2), keepdim=True).clamp_min(1e-12) * 2
    gap = (value * share).sum((-1, -2), keepdim=True) - 1  # both shares sum to 1
    return value - gap / 2


# ------------------------------------------------------------------ the flop, solved to the turn
def parse_range(text: str) -> np.ndarray:
    """[1326] weights of a range string ("AA,AKs:0.5,Td9d:0.2")."""
    out = np.zeros(N, np.float32)
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        name, _, w = part.partition(":")
        weight = float(w) if w else 1.0
        if len(name) == 4:
            out[combo_id(name)] = weight
            continue
        a, b = RANKS.index(name[0]), RANKS.index(name[1])
        ok = ((_HR[:, 0] == a) & (_HR[:, 1] == b)) | ((_HR[:, 0] == b) & (_HR[:, 1] == a))
        if a != b:
            ok &= (_HS[:, 0] == _HS[:, 1]) == (name[2] == "s")
        out[ok] = weight
    return out


def format_range(weights: np.ndarray) -> str:
    return ",".join(f"{COMBOS[i]}:{weights[i]:.4g}" for i in np.flatnonzero(weights > 0))


@dataclass
class FlopNode:
    kind: str  # action | leaf | fold
    put: tuple[float, float]
    player: int = -1  # who acts; at a fold, who folded
    actions: tuple[str, ...] = ()
    children: tuple[int, ...] = ()


def flop_tree(pot: float, stack: float, bets: list[float], raises: list[float], max_raises: int) -> list:
    """The flop betting, sizes in percent of the pot (a raise: of the pot after calling), actions
    in GTOpen's order. Meant for stacks too deep for an all-in on the flop."""
    nodes: list[FlopNode] = []

    def add(put, p, checked, n_raises):
        at = len(nodes)
        nodes.append(FlopNode("action", put, p))
        names, kids = [], []
        facing = put[1 - p] - put[p]

        def child(name, node):
            names.append(name)
            if isinstance(node, FlopNode):
                nodes.append(node)
                kids.append(len(nodes) - 1)
            else:
                kids.append(node)

        if facing > 0:
            child("fold", FlopNode("fold", put, p))
            level = max(put)
            child("call", FlopNode("leaf", (level, level)))
        elif checked:
            child("check", FlopNode("leaf", put))
        else:
            child("check", add(put, 1 - p, True, 0))
        if facing == 0 or n_raises < max_raises:
            for s in bets if facing == 0 else raises:
                to = put[1 - p] + s / 100 * (pot + 2 * put[1 - p])
                if to >= stack:
                    raise ValueError("an all-in on the flop: use the full solver")
                new = (to, put[1]) if p == 0 else (put[0], to)
                child("raise" if facing else "bet", add(new, 1 - p, False, n_raises + (facing > 0)))
        nodes[at].actions, nodes[at].children = tuple(names), tuple(kids)
        return at

    add((0.0, 0.0), 0, False, 0)
    return nodes


class FlopBoard:
    """Everything about a flop that no range changes: the 49 turns' features and equities."""

    def __init__(self, flop: list[str], device: str = "cpu"):
        cards = [CARD_INDEX[c] for c in flop]
        self.cards = cards
        self.device = device
        rest = [c for c in range(52) if c not in cards]
        self.turns = rest
        self.live = np.flatnonzero(HAS[:, cards].sum(1) == 0)  # 1176 combos
        pairs = list(itertools.combinations(rest, 2))
        scores = hand_scores(np.array([[*cards, a, b] for a, b in pairs]))
        where = {t: [i for i, p in enumerate(pairs) if t in p] for t in rest}
        f = [turn_features([*cards, t], scores[where[t]])[self.live] for t in rest]
        self.features = torch.from_numpy(np.stack(f)).to(device)  # [turn, hand, FEATURES]
        self.equity = self._equity(torch.from_numpy(scores[:, self.live]).to(device), pairs)
        has = torch.from_numpy(HAS[self.live]).to(device)
        self.compat = torch.from_numpy(COMPAT[np.ix_(self.live, self.live)]).to(device)
        self.on_turn = 1 - has[:, rest].T  # [turn, hand] the turn card is not one of his

    def _equity(self, scores: torch.Tensor, pairs: list[tuple[int, int]]) -> torch.Tensor:
        """[turn, hand, hand] equity once the turn is out; 0 for pairs that share a card."""
        at = {t: k for k, t in enumerate(self.turns)}
        h = scores.shape[1]
        wins = torch.zeros(len(at), h, h, dtype=torch.int8, device=scores.device)
        for (t, r), row in zip(pairs, scores, strict=True):  # a turn and river, or the reverse
            x, y = row[:, None], row[None]
            half = (x > y).to(torch.int8).add_(x >= y)
            half.mul_(x >= 0).mul_(y >= 0)
            wins[at[t]] += half
            wins[at[r]] += half
        compat = torch.from_numpy(COMPAT[np.ix_(self.live, self.live)]).to(scores.device)
        return wins.float().mul_(compat / (2 * 44))  # 44 rivers miss both hands and the turn


class FlopNetSolve:
    """Discounted CFR on the flop betting, with a :class:`TurnNet` (``net``) behind it. ``net``
    None: the hand is checked down after the flop."""

    def __init__(
        self,
        board: FlopBoard,
        ranges: tuple[np.ndarray, np.ndarray],
        pot: float,
        stack: float,
        net: TurnNet | None,
        bets: list[float],
        raises: list[float],
        max_raises: int = 1,
        bonus: dict[tuple[int, int], float] | None = None,
    ) -> None:
        """``bonus``: chips a player gets for taking an action, (node, action) -> chips. Bends the
        play into lines an equilibrium hardly takes, to make training ranges for them."""
        self.bonus = bonus or {}
        self.b, self.net, self.pot, self.stack = board, net, pot, stack
        self.nodes = flop_tree(pot, stack, bets, raises, max_raises)
        dev = board.device
        self.range = [torch.from_numpy(r[board.live]).float().to(dev) for r in ranges]
        self.leaves = [i for i, n in enumerate(self.nodes) if n.kind == "leaf"]
        self.leaf_pot = torch.tensor([pot + sum(self.nodes[i].put) for i in self.leaves], device=dev)
        self.leaf_put = torch.tensor([self.nodes[i].put[0] for i in self.leaves], device=dev)
        self.spr = (stack - self.leaf_put) / self.leaf_pot
        h = len(board.live)
        acts = {i: len(n.actions) for i, n in enumerate(self.nodes) if n.kind == "action"}
        self.regret = {i: torch.zeros(a, h, device=dev) for i, a in acts.items()}
        self.total = {i: torch.zeros(a, h, device=dev) for i, a in acts.items()}
        self.iterations = 0
        # chance of each turn card, given two hands that both miss it
        self.p_turn = 1 / (len(board.turns) - 4)
        if net is not None:
            with torch.no_grad():
                self.pool, self.func = net.embed(board.features)  # [turn, hand, k]
                self.texture = board.features[:, :, HIST + 7 :].amax(1)
        self.last_reach: torch.Tensor | None = None  # [turn, leaf, 2, hand] at the last iteration

    # ------------------------------------------------------------------ leaves
    def leaf_values(self, reach: torch.Tensor) -> torch.Tensor:
        """Counterfactual values in chips (what was put in on the flop taken off).
        ``reach``: [leaf, 2, hand] -> [leaf, 2, hand]."""
        b = self.b
        r = reach[None] * b.on_turn[:, None, None]  # [turn, leaf, 2, hand]
        self.last_reach = r
        other = r.flip(2)
        mass = (other @ b.compat) * b.on_turn[:, None, None]
        n_turn, n_leaf = r.shape[:2]
        won = (other.reshape(n_turn, -1, r.shape[-1]) @ b.equity.transpose(1, 2)).view_as(r)
        eq = won / mass.clamp_min(1e-9)
        if self.net is None:
            value = eq
        else:
            w = r / r.sum(-1, keepdim=True).clamp_min(1e-9)
            cells = eq_cells(eq)
            pooled = torch.cat(
                [(w.flatten(1, 2) @ self.pool).unflatten(1, (n_leaf, 2)), eq_histogram(w, cells)], -1
            )
            c = self.net.head(
                pooled, self.spr.expand(n_turn, -1), self.texture[:, None].expand(-1, n_leaf, -1)
            )
            value = zero_sum(eq + self.net.correction(self.func, c, cells), r * mass)
        chips = value * self.leaf_pot[None, :, None, None] - self.leaf_put[None, :, None, None]
        return (chips * mass).sum(0) * self.p_turn

    # ------------------------------------------------------------------ CFR
    def _current(self, i: int) -> torch.Tensor:
        pos = self.regret[i].clamp_min(0)
        tot = pos.sum(0)
        return torch.where(tot > 0, pos / tot.clamp_min(1e-12), 1 / len(pos))

    @torch.no_grad()
    def _sweep(self, strategy) -> tuple[dict, dict]:
        """Reaches and counterfactual values of both players at every node under ``strategy``."""
        reach = {0: torch.stack(self.range)}
        sigma = {}
        for i, n in enumerate(self.nodes):  # parents come before their children
            if n.kind != "action":
                continue
            sigma[i] = strategy(i)
            for a, c in enumerate(n.children):
                r = reach[i].clone()
                r[n.player] *= sigma[i][a]
                reach[c] = r
        value = {}
        at_leaves = self.leaf_values(torch.stack([reach[i] for i in self.leaves]))
        for k, i in enumerate(self.leaves):
            value[i] = at_leaves[k]
        for i in reversed(range(len(self.nodes))):
            n = self.nodes[i]
            if n.kind == "fold":
                mass = reach[i].flip(0) @ self.b.compat
                gain = torch.tensor([-n.put[0], -n.put[1]], device=mass.device)
                gain[1 - n.player] += self.pot + sum(n.put)
                value[i] = mass * gain[:, None]
            elif n.kind == "action":
                v = torch.stack([value[c] for c in n.children])  # [action, 2, hand]
                for act in range(len(n.children)):
                    if (i, act) in self.bonus:
                        against = reach[i][1 - n.player] @ self.b.compat
                        v[act, n.player] += self.bonus[i, act] * against
                out = v.sum(0)
                out[n.player] = (v[:, n.player] * sigma[i]).sum(0)
                value[i] = out
                value[i, "actions"] = v[:, n.player]
        return reach, value

    @torch.no_grad()
    def run(self, iterations: int, alpha: float = 1.5, gamma: float = 2.0) -> FlopNetSolve:
        for _ in range(iterations):
            self.iterations += 1
            t = self.iterations
            reach, value = self._sweep(self._current)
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

    def paths(self) -> dict[tuple[int, ...], int]:
        """Action-index path from the root -> node, decisions only."""
        out = {(): 0}
        todo = [()]
        while todo:
            p = todo.pop()
            for a, c in enumerate(self.nodes[out[p]].children):
                if self.nodes[c].kind == "action":
                    out[(*p, a)] = c
                    todo.append((*p, a))
        return out

    def strategy(self, i: int) -> dict[str, list[float]]:
        """Average strategy at a decision, per combo of the acting player's range."""
        s = self.average(i).T.cpu().numpy()
        inside = self.range[self.nodes[i].player].cpu().numpy() > 0
        return {COMBOS[self.b.live[j]]: [float(x) for x in s[j]] for j in np.flatnonzero(inside)}


def load_net(path: str, device: str = "cpu") -> TurnNet:
    d = torch.load(path, map_location=device, weights_only=True)
    net = TurnNet(**d["config"])
    net.load_state_dict(d["state"])
    return net.to(device).eval()


def save_net(net: TurnNet, path: str, **info) -> None:
    torch.save({"config": net.config, "state": net.state_dict(), "info": info}, path)

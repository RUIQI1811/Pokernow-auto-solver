"""Depth-limited solve of one betting street with three (or a few more) players (Pluribus' idea).

Pluribus (Brown & Sandholm 2019) does not solve a multiway flop to the river. It stops at the
end of the street (or after the second raise) and lets every player still in the hand choose,
per hand and without showing it, how he plays the rest: the baseline strategy or the baseline
biased toward folding, calling or raising (that probability times 5, renormalized). A strategy
that only works against one way of finishing the hand does not survive that choice.

This module does the same for one street:

* the street's own betting is solved for every combo (no card abstraction), one raise at most;
* at the end of the street the board is run out (a few sampled runouts per iteration) and the
  hands fall into strength bins on the final board. The rest of the hand is ONE more betting
  round at that strength, played with fixed baseline frequencies (:func:`continuation_policy`)
  under the four styles above. We have no multiway baseline strategy as Pluribus had, so this
  small rule stands in for it;
* on the river there is nothing left to play: the end of the street is the showdown.

The solver is linear CFR with regret matching+ and simultaneous updates, in numpy. Three or
more players have no guarantee to reach an equilibrium (nor had Pluribus).

Approximations, all in the values and not in the rules of the game: an opponent's hand is
independent of the other opponents' hands (cards shared with our own hand are removed), hands
in the same strength bin split the pot, and every player is given the same stack (the shortest
one). Amounts are chips put in since the start of the street; the pot at the root is dead money.

A player we have a read on (:class:`SeatRead`) is held to it with probability ``trust`` at every
decision and is free otherwise, as with the heads-up locks (:mod:`apai.solvers.locking`): on this
street the hands that lose least by it change their action until his fold / passive / aggressive
shares are the read's; in the rest of the hand he bets and calls with his best hands, as often as
the read says.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from phevaluator import Card

from apai.agents.hand_strength import FULL_DECK
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE

try:  # the C function: a street ranks some 200,000 hands, and the wrapper takes most of that time
    from phevaluator._pheval import evaluate_7cards
except ImportError:
    from phevaluator.evaluator import evaluate_7cards

STYLES = ("normal", "fold", "call", "raise")
BIAS = 5.0
# Every player is taken to act at random this often. Without it, the answer to a bet nobody
# makes in the solution is never trained, and real players make such bets all the time.
TREMBLE = 0.05
Range = list[tuple[str, float]]
STREET = {3: "flop", 4: "turn", 5: "river"}
_GROUP = {"fold": FOLD, "check": PASSIVE, "call": PASSIVE, "bet": AGGRESSIVE, "raise": AGGRESSIVE}
LOCK_EVERY = 10  # iterations between two fits of the hands to a read
LOCK_SOFT = 0.03  # pots of value within which a hand mixes when it is fitted to a read


@dataclass
class SeatRead:
    """A read on one player. ``targets``: (street, role, situation) -> [fold, passive,
    aggressive] shares or None, as :class:`~apai.agents.offset_gto.ReadTracker` gives them.
    ``trust``: how often he is held to it."""

    targets: Callable[[str, str, str], np.ndarray | None]
    trust: float


@dataclass
class MultiShape:
    """Sizes in percent of the pot. A raise is a percentage of the pot after calling."""

    bets: tuple[float, ...] = (33.0, 75.0)
    raises: tuple[float, ...] = (100.0,)
    max_raises: int = 1  # raises after the first bet
    allin_threshold: float = 0.85  # a bet of this share of the stack is all-in
    allin_spr: float = 1.5  # offer an all-in bet when the stack is at most this many pots


@dataclass
class Node:
    kind: str  # action | leaf | fold
    put: tuple[float, ...]
    live: tuple[bool, ...]
    player: int = -1
    actions: list[tuple[str, float]] = field(default_factory=list)  # (kind, street total after it)
    children: list[int] = field(default_factory=list)


def build_tree(n: int, pot: float, stack: float, shape: MultiShape) -> list[Node]:
    """One betting street, player 0 first. ``leaf``: the street is over with two or more in."""
    nodes: list[Node] = []

    def add(put, live, todo, raises) -> int:
        idx = len(nodes)
        if sum(live) == 1:
            nodes.append(Node("fold", put, live))
            return idx
        if not todo:
            nodes.append(Node("leaf", put, live))
            return idx
        p, rest = todo[0], todo[1:]
        node = Node("action", put, live, p)
        nodes.append(node)
        top = max(put)
        total = pot + sum(put)

        def step(kind, to, new_live, new_todo, r):
            new_put = tuple(to if j == p else x for j, x in enumerate(put))
            node.actions.append((kind, to))
            node.children.append(add(new_put, new_live, new_todo, r))

        if top > put[p]:
            step("fold", put[p], tuple(a and j != p for j, a in enumerate(live)), rest, raises)
            step("call", top, live, rest, raises)
        else:
            step("check", put[p], live, rest, raises)
        if top >= stack or (top > 0 and raises >= shape.max_raises):
            return idx
        if top == 0:
            sizes = [total * s / 100 for s in shape.bets]
            if stack <= shape.allin_spr * total:
                sizes.append(stack)
        else:
            after_call = total + top - put[p]
            sizes = [top + after_call * s / 100 for s in shape.raises]
        tos = sorted({stack if s >= shape.allin_threshold * stack else s for s in sizes})
        others = [(p + k) % n for k in range(1, n)]
        for to in tos:
            step("raise" if top else "bet", to, live, [j for j in others if live[j]], raises + (top > 0))
        return idx

    add((0.0,) * n, (True,) * n, list(range(n)), 0)
    return nodes


# ------------------------------------------------------------------ the rest of the hand
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def continuation_policy(strength: np.ndarray, n_opp: int, bet: float) -> tuple[np.ndarray, np.ndarray]:
    """Baseline for the one betting round after the street, as (bet, call) probabilities.

    ``strength``: share of the starting ranges a hand beats on the final board; ``bet`` in
    pots. Bets the top hands (about 35% of them against one opponent, 20% against two) with
    bluffs from the bottom at the usual ratio, thinner with more players; calls often enough
    that the callers together keep a bluff from profiting."""
    value = 0.35 ** ((n_opp + 1) / 2)
    bluff = value * bet / (1 + 2 * bet) / n_opp
    p_bet = _sigmoid((strength - (1 - value)) / 0.03) + bluff / 0.25 * (strength < 0.25)
    defend = 1 - (bet / (1 + bet)) ** (1 / n_opp)
    p_call = _sigmoid((strength - (1 - defend)) / 0.03)
    return np.clip(p_bet, 0.02, 0.98), np.clip(p_call, 0.02, 0.98)


def styled(p_bet: np.ndarray, p_call: np.ndarray, styles: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The baseline under every style: (bet[k, ...], call[k, ...])."""
    bets, calls = [], []
    for s in styles:
        b, c = p_bet, p_call
        if s == "fold":
            c = c / (c + BIAS * (1 - c))
        elif s == "call":  # checking is the passive action when there is no bet
            b, c = b / (b + BIAS * (1 - b)), BIAS * c / (BIAS * c + 1 - c)
        elif s == "raise":
            b = BIAS * b / (BIAS * b + 1 - b)
        bets.append(b)
        calls.append(c)
    return np.stack(bets), np.stack(calls)


def fit_shares(
    value: np.ndarray, reach: np.ndarray, target: np.ndarray, shift: np.ndarray, soft: float, steps: int = 20
) -> np.ndarray:
    """[action, hand] strategy whose ``reach``-weighted action shares are ``target``, moving the
    hands that lose least ``value`` ([action, hand]). Every hand takes the action with the best
    value plus a bonus per action, mixing over ``soft`` of value; ``shift`` holds the bonuses
    (updated in place, so the next fit starts from them)."""
    target = np.maximum(target, 1e-4)
    target = target / target.sum()
    base = value / soft
    w = reach / max(float(reach.sum()), 1e-12)

    def play(bonus):
        x = base + bonus[:, None]
        x = np.exp(x - x.max(axis=0))
        x /= x.sum(axis=0)
        return x, x @ w

    x, share = play(shift)
    for _ in range(steps):
        if np.abs(share - target).max() < 1e-3:
            break
        # Newton's step where it helps, else the scaling step, which always does
        slope = np.diag(share) - (x * w) @ x.T + 1e-4 * np.eye(len(share))
        new = shift + np.clip(np.linalg.solve(slope, target - share), -20, 20)
        x2, share2 = play(new)
        if np.abs(share2 - target).sum() > 0.7 * np.abs(share - target).sum():
            new = shift + np.log(target / np.maximum(share, 1e-12))
            x2, share2 = play(new)
        shift[:] = new - new.max()
        x, share = x2, share2
    return x.astype(np.float32)


def top_share(mass: np.ndarray, share: float) -> np.ndarray:
    """Part of every strength bin (last axis, weakest first) that is in the best ``share`` of
    ``mass``."""
    total = mass.sum(axis=-1, keepdims=True)
    above = total - np.cumsum(mass, axis=-1)
    left = share * total - above
    return np.where(mass > 1e-9, np.clip(left / np.maximum(mass, 1e-9), 0, 1), left > 0)


# a player's part in the one-bet round: checked through, bet, checked then folded/called, ...
_CHECK, _BET, _XFOLD, _XCALL, _FOLD, _CALL = range(6)


@lru_cache
def _round_endings(n: int) -> list[tuple[int, ...]]:
    """Every way a one-bet round between ``n`` players ends, as each player's part in it."""
    out = [(_CHECK,) * n]
    for bettor in range(n):
        for answers in itertools.product((False, True), repeat=n - 1):
            ans = iter(answers)
            parts = []
            for j in range(n):
                if j == bettor:
                    parts.append(_BET)
                    continue
                call = next(ans)
                parts.append((_XCALL if call else _XFOLD) if j < bettor else (_CALL if call else _FOLD))
            out.append(tuple(parts))
    return out


def _parts(b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Chance of every part, given the chances to bet (``b``) and to call (``c``)."""
    return np.stack([1 - b, b, (1 - b) * (1 - c), (1 - b) * c, 1 - c, c])


def _tremble(sigma: np.ndarray) -> np.ndarray:
    return (1 - TREMBLE) * sigma + TREMBLE / len(sigma)


class _LeafGroup:
    """Leaves with the same players in, evaluated together."""

    def __init__(self, idx: list[int], nodes: list[Node], pot: float, stack: float, cont_bet: float):
        self.idx = idx
        self.players = [p for p, a in enumerate(nodes[idx[0]].live) if a]
        self.put = np.array([nodes[i].put for i in idx], dtype=np.float32)  # [leaf, player]
        self.pot = pot + self.put.sum(axis=1)
        behind = np.maximum(stack - self.put.max(axis=1), 0)
        self.bet = np.minimum(self.pot * cont_bet, behind).astype(np.float32)  # 0: all-in already


def _split(below: list[np.ndarray], tie: list[np.ndarray]) -> np.ndarray:
    """Share of the pot against opponents who are weaker (``below``) or equal (``tie``)."""
    if len(below) == 1:
        return below[0] + tie[0] / 2
    if len(below) == 2:  # the general sum below, with fewer steps
        return below[0] * (below[1] + tie[1] / 2) + tie[0] * (below[1] / 2 + tie[1] / 3)
    out = 0.0
    for tied in itertools.product((False, True), repeat=len(below)):
        term = 1.0 / (1 + sum(tied))
        for j, t in enumerate(tied):
            term = term * (tie[j] if t else below[j])
        out = out + term
    return out


class MultiwaySolve:
    """A solved street. Paths are tuples of action indices from the start of the street."""

    def __init__(
        self,
        board: list[str],
        ranges: list[Range],
        pot: float,
        stack: float,
        shape: MultiShape | None = None,
        iterations: int = 200,
        styles: tuple[str, ...] = STYLES,
        cont_bet: float = 0.75,
        runouts: int = 200,
        batch: int = 4,
        bins: int = 64,
        seed: int = 0,
        reads: dict[int, SeatRead] | None = None,
        aggressor: int | None = None,
    ) -> None:
        """``reads``: per player we have one on. ``aggressor``: the last preflop raiser, for the
        roles in the reads (None: nobody raised, -1: he is no longer in the hand).

        ``ranges``: per player in postflop order. ``cont_bet``: size (pots) of the bet in the
        rest of the hand; 0 = checked down. ``batch``: runouts sampled per iteration."""
        self.board, self.pot, self.stack = list(board), float(pot), float(stack)
        self.shape = shape or MultiShape()
        self.n = len(ranges)
        self.nodes = build_tree(self.n, self.pot, self.stack, self.shape)
        self.styles = styles
        self.rng = np.random.default_rng(seed)
        dead = set(board)
        self.combos: list[list[str]] = []
        self.weights: list[np.ndarray] = []
        for r in ranges:
            live = [(c, w) for c, w in r if w > 0 and c[:2] not in dead and c[2:] not in dead]
            top = max((w for _, w in live), default=0.0)
            live = [(c, w / top) for c, w in live if w / top > 1e-3]
            if not live:
                raise ValueError("a range has no combo left on this board")
            self.combos.append([c for c, _ in live])
            self.weights.append(np.array([w for _, w in live], dtype=np.float32))
        self._index = [{frozenset((c[:2], c[2:])): i for i, c in enumerate(cs)} for cs in self.combos]
        self._setup_cards()
        self._setup_runouts(runouts, bins)
        self._aggressor = aggressor
        self.reads = {p: r for p, r in (reads or {}).items() if r.trust > 0}
        self._setup_locks()
        self._setup_leaves(cont_bet if len(board) < 5 else 0.0)
        self.regret = {
            i: np.zeros((len(nd.actions), len(self.weights[nd.player])), np.float32)
            for i, nd in enumerate(self.nodes)
            if nd.kind == "action"
        }
        self.avg = {i: np.zeros_like(r) for i, r in self.regret.items()}
        self.batch = min(batch, self.n_runouts)
        self.iterations = 0
        self._skip = iterations // 4
        self.run(iterations)

    # ------------------------------------------------------------------ setup
    def _setup_cards(self) -> None:
        cards = {c: i for i, c in enumerate(FULL_DECK)}
        self._has = []  # [hand, 52]
        self._cards = []  # [hand, 2]
        for cs in self.combos:
            m = np.zeros((len(cs), 52), np.float32)
            for i, c in enumerate(cs):
                m[i, cards[c[:2]]] = m[i, cards[c[2:]]] = 1
            self._has.append(m)
            self._cards.append(np.array([[cards[c[:2]], cards[c[2:]]] for c in cs]))
        # same[i][j]: hands both can hold, as (places in player i's list, places in player j's)
        self._same = [
            [
                (np.array([a for a, _ in both], np.int64), np.array([b for _, b in both], np.int64))
                for index in self._index
                for both in [[(a, index[h]) for h, a in mine.items() if h in index]]
            ]
            for mine in self._index
        ]

    def _next_to(
        self, i: int, j: int, reach: np.ndarray, by_card: np.ndarray, total: np.ndarray
    ) -> np.ndarray:
        """Player j's reach ([end, hand]) that shares no card with each hand of player i.
        ``by_card``: his reach by card held."""
        c = self._cards[i]
        out = total - by_card.take(c[:, 0], axis=1) - by_card.take(c[:, 1], axis=1)
        # the identical hand was subtracted once for each of its two cards
        mine, his = self._same[i][j]
        out[:, mine] += reach[:, his]
        return np.maximum(out, 0, out=out)

    def _setup_runouts(self, limit: int, bins: int) -> None:
        stub = [c for c in FULL_DECK if c not in self.board]
        outs = list(itertools.combinations(stub, 5 - len(self.board)))
        if len(outs) > limit:
            outs = [outs[i] for i in self.rng.choice(len(outs), limit, replace=False)]
        self.n_runouts, self.n_bins = len(outs), bins
        union = sorted({c for cs in self.combos for c in cs})
        pos = {c: i for i, c in enumerate(union)}
        where = [np.array([pos[c] for c in cs]) for cs in self.combos]
        mass = np.zeros(len(union))
        for w, at in zip(self.weights, where, strict=True):
            np.add.at(mass, at, w / w.sum() / self.n)
        # bin of every hand on every runout (-1: the runout uses one of its cards)
        self._bin = [np.full((len(outs), len(cs)), -1, np.int64) for cs in self.combos]
        self._strength = np.zeros((len(outs), bins), np.float32)
        card = {c: Card.to_id(c) for c in FULL_DECK}
        first, second = [card[c[:2]] for c in union], [card[c[2:]] for c in union]
        for r, out in enumerate(outs):
            full = [card[c] for c in (*self.board, *out)]
            used = set(full)
            # evaluator: lower is better; negate so that higher is stronger
            rank = np.array(
                [
                    -1e9 if a in used or b in used else -evaluate_7cards(a, b, *full)
                    for a, b in zip(first, second, strict=True)
                ]
            )
            blocked = rank == -1e9
            m = np.where(blocked, 0, mass)
            values, inv = np.unique(rank, return_inverse=True)
            per = np.bincount(inv, weights=m, minlength=len(values))
            total = max(per.sum(), 1e-12)
            beaten = (np.cumsum(per) - per / 2) / total  # ties count half
            # equal hands always share a bin
            b = np.minimum((beaten * bins).astype(np.int64), bins - 1)
            for p, at in enumerate(where):
                self._bin[p][r] = np.where(blocked[at], -1, b[inv[at]])
            self._strength[r] = (np.arange(bins) + 0.5) / bins
        k = 5 - len(self.board)
        left = 52 - len(self.board)
        # chance that a runout misses a given hand: showdown masses are scaled back by it
        self._miss = math.comb(left - 2, k) / math.comb(left, k)

    def _cell(self, player: int, raises: int, aggressor_acted: bool) -> tuple[str, str]:
        """(role, situation) of a decision, as :mod:`apai.features.roles` names them."""
        limped = self._aggressor is None
        role = "limped" if limped else "aggressor" if player == self._aggressor else "caller"
        if raises:
            return role, "facing_bet" if raises == 1 else "facing_raise"
        return role, "no_bet" if role != "caller" else "probe" if aggressor_acted else "donk"

    def _setup_locks(self) -> None:
        """The read of every decision of a player we have one on."""
        self._lock_target: dict[int, np.ndarray] = {}
        self._lock: dict[int, np.ndarray] = {}  # fitted strategies
        street = STREET[len(self.board)]

        def visit(i: int, raises: int, acted: bool) -> None:
            nd = self.nodes[i]
            if nd.kind != "action":
                return
            if nd.player in self.reads:
                t = self.reads[nd.player].targets(street, *self._cell(nd.player, raises, acted))
                if t is not None:
                    self._lock_target[i] = np.asarray(t, float)
            for (kind, _), ch in zip(nd.actions, nd.children, strict=True):
                visit(ch, raises + (kind in ("bet", "raise")), acted or nd.player == self._aggressor)

        visit(0, 0, False)
        # for the fit: summed values and opponents' reach, free play per action, bonuses
        shape = {
            i: (len(self.nodes[i].actions), len(self.weights[self.nodes[i].player]))
            for i in self._lock_target
        }
        self._value = {i: np.zeros(x, np.float64) for i, x in shape.items()}
        self._value_mass = dict.fromkeys(shape, 0.0)
        self._mix = {i: np.zeros(x[0]) for i, x in shape.items()}
        self._shift = {i: np.zeros(x[0]) for i, x in shape.items()}

    def _fit_lock(self, i: int, reach: np.ndarray) -> None:
        groups = np.array([_GROUP[k] for k, _ in self.nodes[i].actions])
        # a bet or raise splits over the sizes as his free play does
        target = np.zeros(len(groups))
        for g in range(3):
            at = np.flatnonzero(groups == g)
            mix = self._mix[i][at]
            if len(at):
                even = np.full(len(at), 1 / len(at))
                target[at] = self._lock_target[i][g] * (mix / mix.sum() if mix.sum() > 1e-9 else even)
        if target.sum() <= 0:
            return
        value = self._value[i] / max(self._value_mass[i], 1e-12)
        self._lock[i] = fit_shares(value, reach, target, self._shift[i], LOCK_SOFT * self.pot)

    def _played(self, strategy: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """What the players do: ``strategy``, mixed with the read where there is one."""
        out = dict(strategy)
        for i, lock in self._lock.items():
            trust = self.reads[self.nodes[i].player].trust
            out[i] = trust * lock + (1 - trust) * strategy[i]
        return out

    def _later_read(self, player: int, live: list[int]) -> tuple[float | None, float | None]:
        """(bet, call) shares of the read for the round after this street."""
        if player not in self.reads or len(self.board) == 5:
            return None, None
        street, targets = STREET[len(self.board) + 1], self.reads[player].targets
        first = self._aggressor in live and self._aggressor < player
        unbet = targets(street, *self._cell(player, 0, first))
        facing = targets(street, *self._cell(player, 1, first))
        return (
            None if unbet is None else float(unbet[AGGRESSIVE] / (unbet[AGGRESSIVE] + unbet[PASSIVE])),
            None if facing is None else float(1 - facing[FOLD]),
        )

    def _setup_leaves(self, cont_bet: float) -> None:
        groups: dict[tuple[bool, ...], list[int]] = {}
        for i, nd in enumerate(self.nodes):
            if nd.kind == "leaf":
                groups.setdefault(nd.live, []).append(i)
        self._groups = [_LeafGroup(v, self.nodes, self.pot, self.stack, cont_bet) for v in groups.values()]
        self._ends = [i for i, nd in enumerate(self.nodes) if nd.kind != "action"]
        self._end_row = {i: r for r, i in enumerate(self._ends)}
        k = len(self.styles)
        self._leaf_regret = [
            {p: np.zeros((len(g.idx), k, len(self.weights[p])), np.float32) for p in g.players}
            for g in self._groups
        ]
        s = (np.arange(self.n_bins, dtype=np.float32) + 0.5) / self.n_bins
        self._policies = []
        self._later = [{p: self._later_read(p, g.players) for p in g.players} for g in self._groups]
        for g in self._groups:
            rows = []
            for size in g.bet / g.pot:  # the bet is smaller than cont_bet when stacks run out
                if size <= 0:
                    b, c = np.zeros((k, self.n_bins)), np.ones((k, self.n_bins))
                else:
                    b, c = styled(*continuation_policy(s, len(g.players) - 1, float(size)), self.styles)
                rows.append(_parts(b, c))
            self._policies.append(np.stack(rows).astype(np.float32))  # [leaf, part, style, bin]

    def _with_read(self, g: int, player: int, mass: np.ndarray, style: np.ndarray):
        """The policy and style weights of a player with a read on the rest of the hand: the
        read is one more style, taken with chance ``trust``. ``mass``: his hands by [leaf, bin]."""
        policy = self._policies[g]
        bet, call = self._later[g][player]
        if bet is None and call is None:
            return policy, style
        normal = policy[:, :, self.styles.index("normal") if "normal" in self.styles else 0]
        b = normal[:, _BET] if bet is None else top_share(mass, bet)
        c = normal[:, _CALL] if call is None else top_share(mass, call)
        behind = (self._groups[g].bet > 0)[:, None]
        read = _parts(np.where(behind, b, 0), np.where(behind, c, 1)).transpose(1, 0, 2)
        trust = self.reads[player].trust
        held = np.full((len(style), 1, style.shape[2]), trust, np.float32)
        return (
            np.concatenate([policy, read[:, :, None].astype(np.float32)], axis=2),
            np.concatenate([(1 - trust) * style, held], axis=1),
        )

    # -------------------------------------------------------------------- cfr
    @staticmethod
    def _match(regret: np.ndarray, axis: int) -> np.ndarray:
        s = regret.sum(axis=axis, keepdims=True)
        n = regret.shape[axis]
        return np.where(s > 0, regret / np.where(s > 0, s, 1), 1.0 / n)

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.iterations += 1
            self._iterate(self.iterations)

    def _reaches(self, strategy) -> list[list[np.ndarray]]:
        """Per node, every player's reach (children come after their parent)."""
        reach: list = [None] * len(self.nodes)
        reach[0] = list(self.weights)
        for i, nd in enumerate(self.nodes):
            if nd.kind != "action":
                continue
            sigma = _tremble(strategy[i])
            for a, ch in enumerate(nd.children):
                r = list(reach[i])
                r[nd.player] = r[nd.player] * sigma[a]
                reach[ch] = r
        return reach

    def _iterate(self, t: int) -> None:
        strategy = {i: self._match(r, 0) for i, r in self.regret.items()}
        played = self._played(strategy)
        reach = self._reaches(played)
        values = self._end_values(reach, t)
        node_values: list = [None] * len(self.nodes)
        for i in range(len(self.nodes) - 1, -1, -1):
            nd = self.nodes[i]
            if nd.kind != "action":
                node_values[i] = [values[p][self._end_row[i]] for p in range(self.n)]
                continue
            kids = [node_values[c] for c in nd.children]
            mine = np.stack([k[nd.player] for k in kids])
            free = (strategy[i] * mine).sum(axis=0)
            ev = free if i not in self._lock else (played[i] * mine).sum(axis=0)
            node_values[i] = [
                ev if p == nd.player else sum((k[p] for k in kids[1:]), kids[0][p]) for p in range(self.n)
            ]
            reg = self.regret[i]
            # linear CFR: older regrets fade by t / (t + 1)
            reg *= t / (t + 1)
            np.maximum(reg + mine - free, 0, out=reg)
            if i in self._lock_target:
                mass = [float(r.sum()) for p, r in enumerate(reach[i]) if p != nd.player]
                self._value[i] += t * mine
                self._value_mass[i] += t * math.prod(mass)
                self._mix[i] += t * (strategy[i] @ reach[i][nd.player])
                if t % LOCK_EVERY == 0:
                    self._fit_lock(i, reach[i][nd.player])
            if t > self._skip:  # the first iterations are close to random play
                self.avg[i] += t * reach[i][nd.player] * played[i]
        self.root_values = node_values[0]

    def _end_values(self, reach, t: int) -> list[np.ndarray]:
        """Per player, [end node, hand] value weighted by the opponents' reaches."""
        n = self.n
        at_end = [np.stack([reach[i][p] for i in self._ends]) for p in range(n)]
        total = [np.maximum(r.sum(axis=1, keepdims=True), 1e-12) for r in at_end]
        # opponents' reach that is possible next to each of our hands
        by_card = [r @ has for r, has in zip(at_end, self._has, strict=True)]
        opp = [
            math.prod(self._next_to(i, j, at_end[j], by_card[j], total[j]) for j in range(n) if j != i)
            for i in range(n)
        ]
        out = [np.zeros_like(a) for a in at_end]
        for r, i in enumerate(self._ends):
            nd = self.nodes[i]
            for p in range(n):
                if not nd.live[p]:
                    out[p][r] = -nd.put[p]
                elif nd.kind == "fold":
                    out[p][r] = self.pot + sum(nd.put) - nd.put[p]
        sample = self.rng.choice(self.n_runouts, self.batch, replace=False)
        onehot, seen, column = [], [], []
        for p in range(n):
            b = self._bin[p][sample]  # [runout, hand]
            m = np.zeros((b.shape[1], self.batch, self.n_bins), np.float32)
            rr, hh = np.nonzero(b >= 0)
            m[hh, rr, b[rr, hh]] = 1
            onehot.append(m.reshape(b.shape[1], -1))
            column.append(np.where(b >= 0, b, self.n_bins))
            seen.append(np.maximum((b >= 0).sum(axis=0), 1).astype(np.float32))
        k = len(self.styles)
        for gi, (g, regrets) in enumerate(zip(self._groups, self._leaf_regret, strict=True)):
            rows = [self._end_row[i] for i in g.idx]
            style = {p: self._match(regrets[p], 1) for p in g.players}
            # each player's hands by strength bin and part played: [leaf, part, runout, bin]
            hist, policy, weight = {}, {}, {}
            for p in g.players:
                hands = at_end[p][rows] / total[p][rows]
                policy[p], weight[p] = self._policies[gi], style[p]
                if p in self.reads:
                    mass = (hands @ onehot[p]).reshape(len(rows), self.batch, self.n_bins).sum(axis=1)
                    policy[p], weight[p] = self._with_read(gi, p, mass, style[p])
                share = hands[:, None, :] * weight[p]
                # flattened: numpy multiplies two plain matrices much faster than a stack of them
                h = share.reshape(-1, share.shape[2]) @ onehot[p]
                h = h.reshape(len(rows), -1, self.batch, self.n_bins)
                hist[p] = np.einsum("lskb,lkrb->lsrb", policy[p], h / self._miss)
            cum = {p: np.cumsum(h, axis=-1) - h for p, h in hist.items()}
            for p in g.players:
                v = self._leaf_values(g, hist, cum, p)  # [leaf, part, runout, bin]
                by_style = np.einsum("lskb,lsrb->lkrb", policy[p], v)
                # back from bins to hands; a hand the runout blocks gets nothing from it
                val = self._to_hands(by_style, column[p])
                val /= seen[p]  # [leaf, style, hand]
                out[p][rows] = (weight[p] * val).sum(axis=1)
                ev = (style[p] * val[:, :k]).sum(axis=1)
                reg = regrets[p]
                reg *= t / (t + 1)
                beside = opp[p][rows][:, None, :]
                np.maximum(reg + (val[:, :k] - ev[:, None, :]) * beside, 0, out=reg)
        return [o * m for o, m in zip(out, opp, strict=True)]

    def _to_hands(self, by_bin: np.ndarray, column: np.ndarray) -> np.ndarray:
        """[leaf, style, hand] sum over the runouts of ``by_bin`` ([leaf, style, runout, bin]) at
        each hand's bin (``column``: [runout, hand], ``n_bins`` where the runout blocks it)."""
        leaves, styles = by_bin.shape[:2]
        table = np.zeros((self.batch, self.n_bins + 1, leaves * styles), np.float32)
        table[:, :-1] = by_bin.reshape(-1, self.batch, self.n_bins).transpose(1, 2, 0)
        out = table[0].take(column[0], axis=0)
        for r in range(1, self.batch):
            out += table[r].take(column[r], axis=0)
        return out.T.reshape(leaves, styles, -1)

    def _leaf_values(
        self, g: _LeafGroup, hist: dict[int, np.ndarray], cum: dict[int, np.ndarray], me: int
    ) -> np.ndarray:
        """Our payoff per part we play and strength bin, over the opponents' hands. ``cum``: their
        mass below each bin."""
        mass = {j: h.sum(axis=-1, keepdims=True) for j, h in hist.items() if j != me}
        seat = g.players.index(me)
        v = np.zeros_like(hist[me])
        pot, bet = g.pot[:, None, None], g.bet[:, None, None]
        put = g.put[:, me][:, None, None]
        for parts in _round_endings(len(g.players)):
            mine = parts[seat]
            others = [(j, parts[k]) for k, j in enumerate(g.players) if j != me]
            prob = 1.0
            for j, s in others:
                prob = prob * mass[j][:, s]
            if mine in (_FOLD, _XFOLD):
                v[:, mine] += -put * prob
                continue
            paid = [(j, s) for j, s in others if s in (_BET, _CALL, _XCALL)]
            stay = others if mine == _CHECK else paid
            gone = 1.0
            for j, s in others:
                if (j, s) not in stay:
                    gone = gone * mass[j][:, s]
            in_bet = 0.0 if mine == _CHECK else 1.0
            final = pot + bet * (in_bet + len(paid))
            share = _split([cum[j][:, s] for j, s in stay], [hist[j][:, s] for j, s in stay]) if stay else 1.0
            v[:, mine] += final * share * gone - (put + bet * in_bet) * prob
        return v

    # ---------------------------------------------------------------- reading
    def node(self, path: tuple[int, ...]) -> Node:
        i = 0
        for a in path:
            i = self.nodes[i].children[a]
        return self.nodes[i]

    def _at(self, path: tuple[int, ...]) -> int:
        i = 0
        for a in path:
            i = self.nodes[i].children[a]
        return i

    def node_strategy(self, path: tuple[int, ...]) -> np.ndarray:
        """[action, hand] average strategy of the player to act."""
        avg = self.avg[self._at(path)]
        s = avg.sum(axis=0, keepdims=True)
        fallback = self._match(self.regret[self._at(path)], 0)
        return np.where(s > 1e-9, avg / np.where(s > 1e-9, s, 1), fallback)

    def strategy(self, path: tuple[int, ...], hole: tuple[str, str]) -> list[float] | None:
        node = self.node(path)
        i = self._index[node.player].get(frozenset(hole))
        return None if i is None else [float(x) for x in self.node_strategy(path)[:, i]]

    def ranges_after(self, path: tuple[int, ...]) -> list[Range]:
        """Every player's range after ``path``: starting weight times his own actions."""
        reach = list(self.weights)
        for k, a in enumerate(path):
            p = self.node(path[:k]).player
            reach[p] = reach[p] * _tremble(self.node_strategy(path[:k]))[a]
        return [
            [(c, float(w)) for c, w in zip(cs, r, strict=True)]
            for cs, r in zip(self.combos, reach, strict=True)
        ]


def translate(node: Node, kind: str, to: float, all_in: bool) -> int | None:
    """Index of the tree action closest to an observed one (bet sizes on a log scale)."""
    kinds = [k for k, _ in node.actions]
    if kind == "fold":
        return kinds.index("fold") if "fold" in kinds else None
    passive = next((i for i, k in enumerate(kinds) if k in ("check", "call")), None)
    if kind in ("check", "call"):
        return passive
    bigger = [i for i, k in enumerate(kinds) if k in ("bet", "raise")]
    if not bigger:
        return None  # a raise the tree has no room for
    if all_in:
        return max(bigger, key=lambda i: node.actions[i][1])
    return min(bigger, key=lambda i: abs(math.log(node.actions[i][1] / max(to, 1e-9))))

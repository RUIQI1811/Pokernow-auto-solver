"""Heads-up betting as the trained read (:mod:`apai.modeling.trained_read`) sees it.

:class:`LineState` follows a hand action by action from public information only and names, before every
action, what the player to act is looking at: street, position, size of the bet faced, stack left, who bet on the
earlier streets, the board. The same code reads finished hands of people (training), hands of the match being
played, and decisions inside a solved tree, so the three can never disagree.

:func:`hand_features` describes every one of the 1326 hands on a board: how good it is now and how much that
can still change.
"""

from __future__ import annotations

import math
from copy import copy
from functools import lru_cache
from itertools import combinations

import numpy as np

from apai.agents.hand_strength import preflop_percentile
from apai.core.types import ActionKind, HandHistory, Street
from apai.eval.card_tables import CARD_INDEX, CARDS, COMBOS, HAS_CARD, strengths

# what a decision can be: fold, check or call, a bet or raise by size (share of the pot after calling), all-in
SIZE_EDGES = (0.4, 0.6, 0.85, 1.3, 2.2)
FOLD, PASSIVE, FIRST_SIZE = 0, 1, 2
ALL_IN = FIRST_SIZE + len(SIZE_EDGES) + 1
N_ACTIONS = ALL_IN + 1
STREETS = (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
RUNOUTS = (
    16  # sampled ways the board can end, enough for fitting; a solve needs all of them (see board_strength)
)
_AGGRESSIVE = (ActionKind.BET, ActionKind.RAISE)
_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)


class LineState:
    """Seat ``button`` posts the small blind. Amounts in chips; ``stack`` is the effective stack."""

    def __init__(self, button: int, small_blind: float, big_blind: float, stack: float) -> None:
        self.button, self.bb, self.stack = button, big_blind, stack
        self.street = 0
        self.actor = button
        self.paid = [0.0, 0.0]
        self.paid[button], self.paid[1 - button] = min(small_blind, stack), min(big_blind, stack)
        self.start = [0.0, 0.0]  # paid when the street began
        self.raises = 0  # bets and raises on this street (the big blind does not count)
        self.acted = 0  # actions on this street
        self.bet_by: list[list[int]] = [[0, 0]]  # street -> bets and raises of each seat
        self.board: tuple[str, ...] = ()

    @property
    def pot(self) -> float:
        return self.paid[0] + self.paid[1]

    @property
    def to_call(self) -> float:
        return max(self.paid) - self.paid[self.actor]

    @property
    def can_raise(self) -> bool:
        return max(self.paid) < self.stack

    def legal(self) -> np.ndarray:
        ok = np.ones(N_ACTIONS, dtype=bool)
        ok[FOLD] = self.to_call > 0
        ok[FIRST_SIZE:] = self.can_raise
        return ok

    def action_class(self, kind: ActionKind, to_total: float) -> int:
        """Class of an action. ``to_total``: what the actor has put into the pot in the whole hand after it."""
        if kind is ActionKind.FOLD:
            return FOLD
        if kind not in _AGGRESSIVE:
            return PASSIVE
        if to_total >= 0.95 * self.stack:
            return ALL_IN
        call = max(self.paid)
        size = (to_total - call) / (self.pot + self.to_call)
        return FIRST_SIZE + sum(size >= e for e in SIZE_EDGES)

    def play(self, kind: ActionKind, to_total: float | None = None) -> LineState:
        """The state after an action of the player to act."""
        s = copy(self)
        s.paid, s.bet_by = list(self.paid), [list(x) for x in self.bet_by]
        i = self.actor
        if kind in _AGGRESSIVE:
            s.paid[i] = min(max(to_total, max(self.paid)), self.stack)
            s.raises += 1
            s.bet_by[-1][i] += 1
        elif kind is ActionKind.CALL:
            s.paid[i] = max(self.paid)
        s.acted += 1
        s.actor = 1 - i
        return s

    def deal(self, board: tuple[str, ...]) -> LineState:
        """The state on the next street."""
        if len(board) != self.street + 3:
            raise ValueError(f"no {STREETS[self.street + 1].value} with a board of {len(board)} cards")
        s = copy(self)
        s.board, s.street = tuple(board), len(board) - 2
        s.start, s.bet_by = list(self.paid), [*self.bet_by, [0, 0]]
        s.raises = s.acted = 0
        s.actor = 1 - self.button
        return s

    def features(self) -> np.ndarray:
        me, him = self.actor, 1 - self.actor
        pot, call = self.pot, self.to_call
        behind = self.stack - max(self.paid)
        before = max(pot - call, 1e-9)  # pot before the bet faced, with it called by neither
        size = call / before if self.street or self.raises else 0.0
        out = [float(self.street == k) for k in range(4)]
        out += [float(me == self.button)]
        out += [
            float(self.raises == 0),
            float(self.raises == 1),
            float(self.raises == 2),
            float(self.raises >= 3),
        ]
        out += [call / (pot + call), math.log1p(4 * min(size, 20.0)), float(call > 0), float(self.can_raise)]
        out += [
            math.log((behind + 0.05 * pot) / pot) / 2,
            math.log(self.stack / self.bb / 100),
            math.log(pot / self.bb) / 3,
        ]
        for k in range(3):
            past = self.bet_by[k] if k < self.street else (0, 0)
            out += [float(past[me] > 0), float(past[him] > 0)]
        out += [float(self.bet_by[self.street][me] > 0), float(self.acted > 0)]
        out += [float(self.street > 0 and sum(self.bet_by[0]) >= 2)]
        return np.array(out + _board_features(self.board), dtype=np.float32)


@lru_cache(maxsize=4096)
def _board_features(board: tuple[str, ...]) -> list[float]:
    if not board:
        return [0.0] * 7
    cards = [CARD_INDEX[c] for c in board]
    suits, ranks = (
        np.bincount([c % 4 for c in cards], minlength=4),
        np.bincount([c // 4 for c in cards], minlength=13),
    )
    have = np.concatenate([ranks[12:], ranks]) > 0  # the ace also counts low
    run = max(int(have[k : k + 5].sum()) for k in range(10))
    return [
        float(suits.max() == 2),
        float(suits.max() == 3),
        float(suits.max() >= 4),
        float((ranks == 2).any()),
        float(ranks.max() >= 3 or (ranks == 2).sum() >= 2),
        run / 5,
        max(cards) // 4 / 12,
    ]


N_PUBLIC = len(LineState(0, 1, 2, 200).features())


@lru_cache(maxsize=1)
def preflop_features() -> np.ndarray:
    """(1326, 6) high card, low card, suited, pair, gap, and the share of hands that are worse."""
    a, b = COMBOS[:, 0], COMBOS[:, 1]
    high, low = np.maximum(a // 4, b // 4), np.minimum(a // 4, b // 4)
    place = np.array([1 - preflop_percentile(CARDS[x], CARDS[y]) for x, y in COMBOS])
    out = [high / 12, low / 12, a % 4 == b % 4, high == low, (high - low) / 12, place]
    return np.stack([np.asarray(x, dtype=np.float32) for x in out], axis=1)


def places(strength: np.ndarray) -> np.ndarray:
    """(boards, 1326) share of all possible hands that each hand beats (ties half); 0 where it cannot be held."""
    n = len(strength)
    key = np.arange(n)[:, None] * 8192 + strength
    counts = np.bincount(key.ravel(), minlength=n * 8192).reshape(n, 8192)
    counts[:, 0] = 0
    total = counts.sum(axis=1)
    middle = np.cumsum(counts, axis=1) - counts / 2
    out = middle[np.arange(n)[:, None], strength] / total[:, None]
    return np.where(strength > 0, out, 0.0)


@lru_cache(maxsize=512)
def board_strength(board: tuple[str, ...], runouts: int | None = None) -> np.ndarray:
    """(1326, 2) mean and spread, over how the board can end, of the share of hands each hand beats.
    ``runouts``: so many sampled ends; None: all, so that hands that differ only by suit names are exactly equal,
    as GTOpen demands of a lock."""
    cards = [CARD_INDEX[c] for c in board]
    rest = [c for c in range(52) if c not in cards]
    ends = np.array(list(combinations(rest, 5 - len(cards))), dtype=int)
    if runouts and len(ends) > runouts:
        rng = np.random.default_rng(sum(c * 53**k for k, c in enumerate(cards)))
        ends = ends[rng.choice(len(ends), runouts, replace=False)]
    s = strengths(np.hstack([np.tile(cards, (len(ends), 1)), ends]))
    p, live = places(s), s > 0
    n = np.maximum(live.sum(axis=0), 1)
    mean = p.sum(axis=0) / n
    spread = np.sqrt(np.maximum((p**2).sum(axis=0) / n - mean**2, 0))
    out = np.stack([mean, spread], axis=1).astype(np.float32)
    out[HAS_CARD[cards].any(axis=0)] = 0
    return out


N_HAND = 6 + 4


def hand_features(board: tuple[str, ...], now: np.ndarray | None = None) -> np.ndarray:
    """(1326, N_HAND) every hand on this board. ``now``: its :func:`board_strength`, if at hand."""
    pre = preflop_features()
    if not board:
        return np.hstack([pre, np.zeros((len(pre), 4), dtype=np.float32)])
    return with_strength(pre, board_strength(tuple(board)) if now is None else now)


def with_strength(pre: np.ndarray, now: np.ndarray) -> np.ndarray:
    mean, spread = now[..., 0], now[..., 1]
    top = -np.log(1.02 - mean) / 4  # tells the best few percent of the hands apart
    return np.concatenate([pre, np.stack([mean, spread, mean**2, top], axis=-1)], axis=-1).astype(np.float32)


def walk(hist: HandHistory):
    """(state before it, action class) for every voluntary action of a heads-up hand; needs the starting stacks."""
    state = LineState(hist.button, hist.small_blind, hist.big_blind, min(hist.starting_stacks))
    for a in hist.actions:
        if a.kind in _POSTS:
            continue
        k = STREETS.index(a.street)
        while state.street < k:
            state = state.deal(tuple(hist.board[: state.street + 3]))
        if a.seat != state.actor:
            raise ValueError(f"seat {a.seat} acts out of turn")
        total = state.start[a.seat] + a.to_amount
        yield state, state.action_class(a.kind, total)
        state = state.play(a.kind, total)

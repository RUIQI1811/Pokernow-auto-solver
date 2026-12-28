"""Who beats whom, for all 1326 hands at once.

:class:`FlopTables` ranks every hand on every possible runout of a flop (1176 boards), from which
exact chances follow: of any hand against a random hand (what the ``_v3`` bots estimate) and of one
hand against each possible hand of the opponent. Before the flop the boards are a large fixed sample.
"""

from __future__ import annotations

from functools import cached_property, lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np
from phevaluator import evaluate_cards

from apai.agents.hand_strength import RANKS, SUITS

CARDS = [r + s for r in RANKS for s in SUITS]
CARD_INDEX = {c: i for i, c in enumerate(CARDS)}
COMBOS = np.array(list(combinations(range(52), 2)))
COMBO_INDEX = np.full((52, 52), -1)
COMBO_INDEX[COMBOS[:, 0], COMBOS[:, 1]] = COMBO_INDEX[COMBOS[:, 1], COMBOS[:, 0]] = np.arange(1326)
HAS_CARD = np.zeros((52, 1326), dtype=bool)  # card, combo
HAS_CARD[COMBOS[:, 0], np.arange(1326)] = HAS_CARD[COMBOS[:, 1], np.arange(1326)] = True
OPPONENTS = 990  # two cards of the 45 that are neither on the board nor mine
PREFLOP_BOARDS = 20_000

# one number per rank, so that the sum over up to seven cards tells the ranks apart
_KEYS = np.array([0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661, 262349, 636345, 1479181])


def combo(cards: tuple[str, ...] | list[str]) -> int:
    return int(COMBO_INDEX[CARD_INDEX[cards[0]], CARD_INDEX[cards[1]]])


@lru_cache(maxsize=1)
def _rank_table() -> np.ndarray:
    """Strength (higher is better) by the key sum of seven cards without a flush."""
    table = np.zeros(4 * int(_KEYS[-1]) + 3 * int(_KEYS[-2]) + 1, dtype=np.int16)
    for ranks in combinations_with_replacement(range(13), 7):
        if max(ranks.count(r) for r in ranks) > 4:
            continue
        key = sum(int(_KEYS[r]) for r in ranks)
        if table[key]:
            raise RuntimeError("two sets of ranks share a key")
        hand = [RANKS[r] + SUITS[s] for r, s in zip(ranks, _no_flush(ranks), strict=True)]
        table[key] = 7463 - evaluate_cards(*hand)
    return table


def _no_flush(ranks: tuple[int, ...]) -> list[int]:
    """Suits for these ranks with at most four cards of any suit."""
    seen: dict[int, int] = {}
    count = [0] * 4
    out = []
    for r in ranks:
        taken = seen.get(r, 0)
        suit = min((s for s in range(4) if not taken >> s & 1), key=lambda s: count[s])
        seen[r] = taken | 1 << suit
        count[suit] += 1
        out.append(suit)
    if max(count) > 4:
        raise RuntimeError("flush")
    return out


@lru_cache(maxsize=1)
def _flush_table() -> np.ndarray:
    """Strength by the ranks (13 bits) held in one suit, 0 when they are fewer than five."""
    table = np.zeros(1 << 13, dtype=np.int16)
    for n in (5, 6, 7):
        for ranks in combinations(range(13), n):
            best = 0
            for five in combinations(ranks, 5):
                best = max(best, 7463 - evaluate_cards(*(RANKS[r] + "s" for r in five)))
            table[sum(1 << r for r in ranks)] = best
    return table


def strengths(boards: np.ndarray) -> np.ndarray:
    """(boards, 1326) strength of every hand on each five-card board, 0 for hands that share a card."""
    rank, suit = boards // 4, boards % 4
    c1, c2 = COMBOS[:, 0], COMBOS[:, 1]
    key = _KEYS[rank].sum(axis=1)[:, None] + (_KEYS[c1 // 4] + _KEYS[c2 // 4])[None, :]
    out = _rank_table()[np.minimum(key, len(_rank_table()) - 1)]
    for s in range(4):
        rows = np.flatnonzero((suit == s).sum(axis=1) >= 3)
        if not len(rows):
            continue
        on_board = np.where(suit[rows] == s, 1 << rank[rows], 0).sum(axis=1)
        mine = np.where(c1 % 4 == s, 1 << c1 // 4, 0) | np.where(c2 % 4 == s, 1 << c2 // 4, 0)
        out[rows] = np.maximum(out[rows], _flush_table()[on_board[:, None] | mine[None, :]])
    for k in range(5):
        out[HAS_CARD[boards[:, k]]] = 0
    return out


def against_random(strength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(boards, 1326) shares of the possible opposing hands that each hand beats and ties."""
    n = len(strength)
    live = strength > 0
    key = np.arange(n)[:, None] * 8192 + strength
    counts = np.bincount(key.ravel(), minlength=n * 8192).reshape(n, 8192)
    counts[:, 0] = 0
    below = np.cumsum(counts, axis=1)
    rows = np.arange(n)[:, None]
    less = below[rows, np.maximum(strength, 1) - 1]
    same = counts[rows, strength]
    # take out the hands that hold one of my cards: grid[b, c, d] is the strength of cards c and d
    grid = np.where(COMBO_INDEX >= 0, strength[:, np.maximum(COMBO_INDEX, 0)], 0).astype(np.int16)
    order = np.argsort(grid, axis=2)
    row = np.take_along_axis(grid, order, axis=2)
    new = np.ones(row.shape, dtype=bool)  # a new strength starts here
    new[..., 1:] = row[..., 1:] != row[..., :-1]
    place = np.arange(52, dtype=np.int16)
    first = np.maximum.accumulate(np.where(new, place, 0), axis=2)
    end = np.where(new, place, 52)[..., 1:]
    after = np.full(row.shape, 52, dtype=np.int16)
    after[..., :-1] = np.minimum.accumulate(end[..., ::-1], axis=2)[..., ::-1]
    lower, equal = np.empty_like(first), np.empty_like(first)
    zeros = (grid == 0).sum(axis=2, dtype=np.int16)[..., None]
    np.put_along_axis(lower, order, first - zeros, axis=2)
    np.put_along_axis(equal, order, after - first, axis=2)
    c1, c2 = COMBOS[:, 0], COMBOS[:, 1]
    less = less - lower[:, c1, c2] - lower[:, c2, c1]
    same = same - equal[:, c1, c2] - equal[:, c2, c1]
    same = same + 1  # my own hand was taken out twice
    return np.where(live, less, 0) / OPPONENTS, np.where(live, same, 0) / OPPONENTS


class FlopTables:
    """Everything about one flop."""

    def __init__(self, flop: list[str]) -> None:
        self.flop = [CARD_INDEX[c] for c in flop]
        rest = [c for c in range(52) if c not in self.flop]
        self.pairs = np.array(list(combinations(rest, 2)))
        boards = np.hstack([np.tile(self.flop, (len(self.pairs), 1)), self.pairs])
        self.strength = strengths(boards)

    @cached_property
    def _random(self) -> tuple[np.ndarray, np.ndarray]:
        return against_random(self.strength)

    def _runouts(self, later: list[str]) -> np.ndarray:
        """Which of the boards contain these turn and river cards."""
        keep = np.ones(len(self.pairs), dtype=bool)
        for c in later:
            keep &= (self.pairs == CARD_INDEX[c]).any(axis=1)
        return keep

    def vs_random(self, later: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Chance of each hand to beat and to tie a random hand, given the later cards dealt."""
        keep = self._runouts(later)
        n = np.maximum((self.strength[keep] > 0).sum(axis=0), 1)
        win, tie = self._random
        return win[keep].sum(axis=0) / n, tie[keep].sum(axis=0) / n

    def vs_each(self, mine: int, later: list[str]) -> np.ndarray:
        """My equity against each hand (ties half), 0 where it cannot be held."""
        return _vs_each(self.strength[self._runouts(later)], mine)


def _vs_each(strength: np.ndarray, mine: int) -> np.ndarray:
    strength = strength[strength[:, mine] > 0]
    me = strength[:, mine][:, None]
    live = strength > 0
    won = ((strength < me) & live).sum(axis=0) + ((strength == me) & live).sum(axis=0) / 2
    won[HAS_CARD[COMBOS[mine]].any(axis=0)] = 0
    return won / np.maximum(live.sum(axis=0), 1)


@lru_cache(maxsize=1)
def _preflop_strength() -> np.ndarray:
    rng = np.random.default_rng(0)
    boards = np.argsort(rng.random((PREFLOP_BOARDS, 52)), axis=1)[:, :5]
    return np.vstack([strengths(b) for b in np.array_split(boards, 20)])


@lru_cache(maxsize=1326)
def preflop_vs_each(mine: int) -> np.ndarray:
    """My equity against each hand before the flop, over a fixed sample of boards."""
    return _vs_each(_preflop_strength(), mine)

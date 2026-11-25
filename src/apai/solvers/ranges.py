"""Hand-class and combo helpers shared with GTOpen.

GTOpen indexes the 169 preflop classes as ``row * 13 + col`` with ranks
0 = deuce .. 12 = ace: pairs on the diagonal, suited hands above it
(row > col) and offsuit hands below it (row < col).
"""

from __future__ import annotations

RANKS = "23456789TJQKA"
SUITS = "cdhs"
NUM_CLASSES = 169


def class_index(c1: str, c2: str) -> int:
    a, b = RANKS.index(c1[0]), RANKS.index(c2[0])
    hi, lo = max(a, b), min(a, b)
    if hi == lo:
        return hi * 13 + hi
    if c1[1] == c2[1]:
        return hi * 13 + lo
    return lo * 13 + hi


def class_label(idx: int) -> str:
    r, c = divmod(idx, 13)
    if r == c:
        return RANKS[r] * 2
    if r > c:
        return RANKS[r] + RANKS[c] + "s"
    return RANKS[c] + RANKS[r] + "o"


def same_combo(a: str, b: str) -> bool:
    """'AhKd' and 'KdAh' are the same combo."""
    return {a[:2], a[2:]} == {b[:2], b[2:]}


def combo_string(cards: tuple[str, ...] | list[str]) -> str:
    return "".join(cards)

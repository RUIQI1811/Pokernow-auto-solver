"""How a heads-up player plays, as counts that work for people and bots alike.

:class:`StyleTally` sums public actions by situation (see :mod:`apai.features.roles`), the size of the
bets and raises, and how strong the shown hands were. The ``_v3`` bots
(:mod:`apai.agents.human_like`) are fitted until their tally looks like that of a group of people.
"""

from __future__ import annotations

import random
from bisect import bisect_right

from apai.core.types import ActionKind, HandHistory, Street
from apai.features.decisions import AGGRESSIVE
from apai.features.roles import role_actions

_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)
SIZE_EDGES = (0.4, 0.6, 0.85, 1.3, 2.2)  # classes of the bet faced, as a share of the pot
SPR_EDGES = (1.0, 2.5)  # stack behind / pot, for how often a bet or raise is all-in
JAM = 0.4  # preflop: a raise to this share of the effective stack counts as a jam
STRENGTH_BINS = 10
MAX_SIZES = 4000  # sizes kept per kind of bet


def spot(street: str, role: str, situation: str, jam: bool = False) -> str:
    """Key of a situation: ``flop|aggressor|no_bet``, ``preflop|preflop|vs_jam``."""
    return f"{street}|{role}|{'vs_jam' if jam else situation}"


def size_kind(street: str, situation: str) -> str:
    """Which size distribution a bet or raise belongs to."""
    if street == "preflop":
        return {"open": "open", "bb_option": "iso", "vs_open": "3bet"}.get(situation, "4bet")
    return f"{street}|{'raise' if situation.startswith('facing') else 'bet'}"


class StyleTally:
    """Counts of one player or a group of players."""

    def __init__(self) -> None:
        self.hands = 0
        self.spots: dict[str, list[int]] = {}  # spot -> fold, check or call, bet or raise
        self.faced: dict[str, list[list[int]]] = {}  # street|situation -> the same per size class
        self.sizes: dict[str, list[float]] = {}  # size kind -> sizes that were not all-in, share of pot
        self.jams: dict[str, list[list[int]]] = {}  # size kind -> [all-in, all] per class of stack / pot
        # street|check, call, bet or raise -> equity against a random hand then, for hands shown later;
        # bets also by size class (``river|bet3``), all-in or not
        self.shown: dict[str, list[int]] = {}
        self.ends = [0, 0]  # hands that saw a flop, that went to showdown

    def observe(self, hist: HandHistory, seat: int, rng: random.Random, strength: bool = True) -> None:
        """Add the public actions of ``seat``. ``strength=False`` skips the shown hands (slow)."""
        self.hands += 1
        eff = min(hist.starting_stacks)
        voluntary = [a for a in hist.actions if a.kind not in _POSTS]
        paid = [0, 0]
        for a in hist.actions:
            if a.kind in _POSTS:
                paid[a.seat] += a.amount
        seen: dict[tuple[str, str], None] = {}
        for a, r in zip(voluntary, role_actions(hist), strict=True):
            pot, behind = sum(paid), eff - paid[a.seat]
            faced_jam = a.street is Street.PREFLOP and max(paid) >= JAM * eff
            paid[a.seat] += a.amount
            if a.seat != seat:
                continue
            key = spot(r.street, r.role, r.situation, faced_jam)
            self.spots.setdefault(key, [0, 0, 0])[r.label] += 1
            if r.facing is not None:
                rows = self.faced.setdefault(
                    f"{r.street}|{r.situation}", [[0, 0, 0] for _ in range(len(SIZE_EDGES) + 1)]
                )
                rows[bisect_right(SIZE_EDGES, r.facing)][r.label] += 1
            if r.label == AGGRESSIVE:
                kind = size_kind(r.street, r.situation)
                all_in = paid[a.seat] >= eff
                rows = self.jams.setdefault(kind, [[0, 0] for _ in range(len(SPR_EDGES) + 1)])
                row = rows[bisect_right(SPR_EDGES, behind / max(pot, 1))]
                row[0] += all_in
                row[1] += 1
                sizes = self.sizes.setdefault(kind, [])
                if not all_in and len(sizes) < MAX_SIZES:
                    sizes.append(r.size)
            if r.street != "preflop":
                faced = r.situation.startswith("facing")
                if r.label == AGGRESSIVE:
                    seen[r.street, "raise" if faced else "bet"] = None
                    if not faced:
                        seen[r.street, f"bet{bisect_right(SIZE_EDGES, r.size)}"] = None
                else:
                    seen[r.street, "call" if faced else "check"] = None
        if len(hist.board) >= 3:
            self.ends[0] += 1
            if len(hist.board) == 5 and voluntary[-1].kind is not ActionKind.FOLD:
                self.ends[1] += 1
        cards = hist.shown.get(seat)
        if strength and cards and seen and len(hist.board) == 5:
            from apai.agents.hand_strength import equity  # here: the agents package imports this module

            by_street = {}
            for street, act in seen:
                if street not in by_street:
                    board = tuple(hist.board[: {"flop": 3, "turn": 4, "river": 5}[street]])
                    by_street[street] = equity(cards, board, 1, 100, rng)
                e = by_street[street]
                bins = self.shown.setdefault(f"{street}|{act}", [0] * STRENGTH_BINS)
                bins[min(int(e * STRENGTH_BINS), STRENGTH_BINS - 1)] += 1

    def merge(self, other: StyleTally) -> None:
        self.hands += other.hands
        for mine, theirs in ((self.spots, other.spots), (self.shown, other.shown)):
            for k, v in theirs.items():
                mine[k] = [x + y for x, y in zip(mine.get(k, [0] * len(v)), v, strict=True)]
        for mine, theirs in ((self.faced, other.faced), (self.jams, other.jams)):
            for k, rows in theirs.items():
                old = mine.get(k, [[0] * len(rows[0]) for _ in rows])
                mine[k] = [[x + y for x, y in zip(a, b, strict=True)] for a, b in zip(old, rows, strict=True)]
        for k, v in other.sizes.items():
            self.sizes[k] = (self.sizes.get(k, []) + v)[: 4 * MAX_SIZES]
        self.ends = [x + y for x, y in zip(self.ends, other.ends, strict=True)]

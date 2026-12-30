"""How a player plays, as counts that work for people and bots alike.

:func:`decisions` names the situation of every voluntary action, :class:`StyleTally` sums what a
player did in each, the size of his bets and raises, and how strong his shown hands were. The
``_v3`` bots (:mod:`apai.agents.human_like`) are fitted until their tally looks like that of a group
of people.

Heads-up situations read ``flop|aggressor|no_bet`` (roles and situations of
:mod:`apai.features.roles`). With more than two players dealt in, preflop situations carry the position
(``preflop|CO|open``), and a ``+`` marks streets with two or more opponents left (``flop+|caller|facing_bet``).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from dataclasses import dataclass

from apai.core.types import ActionKind, HandHistory, Street
from apai.features.decisions import AGGRESSIVE
from apai.features.events import positions
from apai.features.roles import role_actions

_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)
SIZE_EDGES = (0.4, 0.6, 0.85, 1.3, 2.2)  # classes of the bet faced, as a share of the pot
SPR_EDGES = (1.0, 2.5)  # stack behind / pot, for how often a bet or raise is all-in
JAM = 0.4  # preflop: a raise to this share of the effective stack counts as a jam
STRENGTH_BINS = 10
MAX_SIZES = 4000  # sizes kept per kind of bet


@dataclass(frozen=True)
class Decision:
    """One voluntary action and the situation it was taken in."""

    seat: int
    street: str  # with a "+" when two or more opponents are left
    role: str  # preflop role; before the flop the position (heads-up: "preflop")
    situation: str
    label: int  # fold, check or call, bet or raise
    size: float | None  # of a bet or raise, share of the pot
    facing: int | None  # size class of the bet faced after the flop
    spr: int  # class of the stack behind / pot
    all_in: bool  # put in all that the opponents can call

    @property
    def spot(self) -> str:
        return f"{self.street}|{self.role}|{self.situation}"

    @property
    def size_kind(self) -> str:
        """Which size distribution a bet or raise here belongs to."""
        if self.street == "preflop":
            kinds = {"open": "open", "bb_option": "iso", "vs_limp": "iso"}
            if self.situation in kinds:
                return kinds[self.situation]
            return "3bet" if self.situation.startswith("vs_open") else "4bet"
        return f"{self.street}|{'raise' if self.facing is not None else 'bet'}"


def decisions(hist: HandHistory) -> list[Decision]:
    """Every voluntary action of a hand. Needs the starting stacks."""
    ring = hist.n_players > 2
    pos = positions(hist.n_players, hist.button)
    start = hist.starting_stacks
    paid = [0] * hist.n_players
    for a in hist.actions:
        if a.kind in _POSTS:
            paid[a.seat] += a.amount
    live = set(range(hist.n_players))
    raised: list[int] = []  # preflop raisers in order
    called = False  # someone called the open
    out = []
    voluntary = [a for a in hist.actions if a.kind not in _POSTS]
    for a, r in zip(voluntary, role_actions(hist), strict=True):
        others = live - {a.seat}
        eff = min(start[a.seat], max((start[s] for s in others), default=0))
        pot, behind = sum(paid), eff - paid[a.seat]
        street, role, situation = r.street, r.role, r.situation
        if a.street is Street.PREFLOP:
            if max(paid) >= JAM * eff:
                situation = "vs_jam"
            if ring:
                role = pos[a.seat]
                if situation == "vs_open":
                    situation += "_early" if pos[raised[0]] in ("EP", "HJ") else "_late"
                    situation += "_called" if called else ""
                elif situation == "vs_3bet" and a.seat not in raised:
                    situation = "cold_3bet"
        elif len(others) > 1:
            street += "+"
        paid[a.seat] += a.amount
        out.append(
            Decision(
                a.seat,
                street,
                role,
                situation,
                r.label,
                r.size,
                None if r.facing is None else bisect_right(SIZE_EDGES, r.facing),
                bisect_right(SPR_EDGES, behind / max(pot, 1)),
                r.label == AGGRESSIVE and paid[a.seat] >= eff,
            )
        )
        if a.kind is ActionKind.FOLD:
            live.discard(a.seat)
        elif a.street is Street.PREFLOP:
            if r.label == AGGRESSIVE:
                raised.append(a.seat)
                called = False
            elif len(raised) == 1:
                called = True
    return out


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
        self.ends = [0, 0]  # hands in which he saw a flop, went to showdown

    def observe(self, hist: HandHistory, seat: int, rng: random.Random, strength: bool = True) -> None:
        """Add the public actions of ``seat``. ``strength=False`` skips the shown hands (slow)."""
        self.add([d for d in decisions(hist) if d.seat == seat], hist, seat, rng, strength)

    def add(
        self, mine: list[Decision], hist: HandHistory, seat: int, rng: random.Random, strength: bool = True
    ) -> None:
        """Add the decisions of ``seat`` in a hand."""
        self.hands += 1
        seen: dict[tuple[str, str], None] = {}
        for d in mine:
            self.spots.setdefault(d.spot, [0, 0, 0])[d.label] += 1
            if d.facing is not None:
                rows = self.faced.setdefault(
                    f"{d.street}|{d.situation}", [[0, 0, 0] for _ in range(len(SIZE_EDGES) + 1)]
                )
                rows[d.facing][d.label] += 1
            if d.label == AGGRESSIVE:
                rows = self.jams.setdefault(d.size_kind, [[0, 0] for _ in range(len(SPR_EDGES) + 1)])
                rows[d.spr][0] += d.all_in
                rows[d.spr][1] += 1
                sizes = self.sizes.setdefault(d.size_kind, [])
                if not d.all_in and len(sizes) < MAX_SIZES:
                    sizes.append(d.size)
            if d.street != "preflop":
                if d.label == AGGRESSIVE:
                    seen[d.street, "bet" if d.facing is None else "raise"] = None
                    if d.facing is None:
                        seen[d.street, f"bet{bisect_right(SIZE_EDGES, d.size)}"] = None
                else:
                    seen[d.street, "check" if d.facing is None else "call"] = None
        folded = [a.seat for a in hist.actions if a.kind is ActionKind.FOLD]
        if len(hist.board) >= 3 and not any(
            a.seat == seat and a.kind is ActionKind.FOLD and a.street is Street.PREFLOP for a in hist.actions
        ):
            self.ends[0] += 1
            self.ends[1] += len(hist.board) == 5 and seat not in folded and len(folded) < hist.n_players - 1
        cards = hist.shown.get(seat)
        if strength and cards and seen and len(hist.board) == 5:
            from apai.agents.hand_strength import equity  # here: the agents package imports this module

            by_street = {}
            for street, act in seen:
                if street not in by_street:
                    board = tuple(hist.board[: {"flop": 3, "turn": 4, "river": 5}[street.rstrip("+")]])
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

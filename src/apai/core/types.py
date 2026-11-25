"""Core data structures shared by every module.

Modules talk to each other only through these types, so any module (engine,
agent, solver, store) can be swapped without touching the others.

Seats are numbered 0..n-1 clockwise and never change during a session.
Chip amounts are integers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Street(StrEnum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"

    @classmethod
    def from_index(cls, i: int) -> Street:
        return (cls.PREFLOP, cls.FLOP, cls.TURN, cls.RIVER)[i]


class ActionKind(StrEnum):
    POST_SB = "post_sb"
    POST_BB = "post_bb"
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"  # first voluntary chips on a street (preflop: never, the blinds count as a bet)
    RAISE = "raise"


@dataclass(frozen=True)
class Action:
    """A decision returned by an agent.

    ``amount`` is only used for BET/RAISE and means "bet or raise TO this total
    for the street", the convention every solver uses.
    """

    kind: ActionKind
    amount: int | None = None

    @staticmethod
    def fold() -> Action:
        return Action(ActionKind.FOLD)

    @staticmethod
    def check() -> Action:
        return Action(ActionKind.CHECK)

    @staticmethod
    def call() -> Action:
        return Action(ActionKind.CALL)

    @staticmethod
    def raise_to(amount: int) -> Action:
        return Action(ActionKind.RAISE, int(amount))

    @staticmethod
    def bet(amount: int) -> Action:
        return Action(ActionKind.BET, int(amount))


@dataclass(frozen=True)
class LegalActions:
    can_fold: bool
    can_check: bool
    call_amount: int  # chips needed to call (0 when checking is possible)
    min_raise_to: int | None  # None when no bet/raise is possible
    max_raise_to: int | None  # all-in total for the street
    facing_bet: bool  # True when there is something to call (BET vs RAISE naming)


@dataclass(frozen=True)
class ActionRecord:
    """One public event in a hand."""

    street: Street
    seat: int
    kind: ActionKind
    amount: int  # chips this action put in (delta)
    to_amount: int  # player's total bet on the street after the action
    all_in: bool = False


@dataclass(frozen=True)
class PlayerView:
    """What everybody at the table can see about a player."""

    seat: int
    name: str
    stack: int  # chips behind
    street_bet: int  # chips in front of the player on this street
    folded: bool
    all_in: bool


@dataclass(frozen=True)
class Observation:
    """Everything one player is allowed to know when acting.

    It never contains another player's hole cards: an opponent's cards are
    only learned from ``HandHistory.public_view()`` after they are shown.
    """

    hand_id: str
    seat: int
    hole_cards: tuple[str, ...]
    board: tuple[str, ...]
    street: Street
    pot: int  # chips already collected plus current street bets
    players: tuple[PlayerView, ...]
    button: int
    small_blind: int
    big_blind: int
    actions: tuple[ActionRecord, ...]  # public history of this hand so far
    legal: LegalActions

    @property
    def me(self) -> PlayerView:
        return self.players[self.seat]

    @property
    def active_opponents(self) -> list[PlayerView]:
        return [p for p in self.players if p.seat != self.seat and not p.folded]


@dataclass
class HandHistory:
    """Full record of one hand.

    ``hole_cards`` holds every player's cards and is ground truth for analysis
    of the simulator only. Anything that models opponents must use
    ``public_view()``, which keeps only cards that were shown.
    """

    hand_id: str
    table_id: str
    deck_seed: int | None
    players: list[str]  # name per seat
    button: int
    small_blind: int
    big_blind: int
    starting_stacks: list[int]
    hole_cards: dict[int, tuple[str, ...]]
    board: list[str]
    actions: list[ActionRecord] = field(default_factory=list)
    shown: dict[int, tuple[str, ...]] = field(default_factory=dict)
    payoffs: list[int] = field(default_factory=list)  # net chips per seat

    @property
    def n_players(self) -> int:
        return len(self.players)

    def public_view(self) -> HandHistory:
        """Copy with unshown hole cards removed (what a tracker could know)."""
        return HandHistory(
            hand_id=self.hand_id,
            table_id=self.table_id,
            deck_seed=None,
            players=list(self.players),
            button=self.button,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            starting_stacks=list(self.starting_stacks),
            hole_cards=dict(self.shown),
            board=list(self.board),
            actions=list(self.actions),
            shown=dict(self.shown),
            payoffs=list(self.payoffs),
        )

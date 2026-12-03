"""What one seat's screen shows at one moment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeatSnapshot:
    seat: int
    name: str
    stack: int  # chips behind, not counting the bet in front
    bet: int  # chips in front of the player on this street
    folded: bool = False
    in_hand: bool = True  # dealt into this hand (False: sitting out / empty)


@dataclass(frozen=True)
class TableSnapshot:
    """One reading of the table.

    ``hand_number`` is the table's own hand counter when the page shows one;
    otherwise the tracker starts a new hand when our hole cards change.
    ``to_act`` is the seat whose turn it is, or None between actions.
    """

    seats: tuple[SeatSnapshot, ...]
    my_seat: int
    hole_cards: tuple[str, ...]
    board: tuple[str, ...]
    button: int
    small_blind: int
    big_blind: int
    to_act: int | None
    hand_number: int | None = None
    hand_over: bool = False  # the table is showing a finished hand (winner marked)

    def seat(self, s: int) -> SeatSnapshot:
        for x in self.seats:
            if x.seat == s:
                return x
        raise KeyError(s)

    @property
    def max_bet(self) -> int:
        return max((s.bet for s in self.seats if s.in_hand), default=0)

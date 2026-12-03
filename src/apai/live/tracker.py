"""Turn a stream of table snapshots into a hand's public history.

The page shows the current state, not the actions that led to it, so the
tracker infers each action from what changed between two readings:

- a player's bet went up: call, bet or raise (named by the street's max bet
  before it);
- a player is newly folded: fold;
- the turn passed on (or the street ended) and the player who had it put in
  nothing and did not fold: check.

Readings must be taken often enough that the turn passes at most once
between two of them; if several players changed at once they are taken in
seat order starting from the player who had the turn, which is the betting
order. At the end of a hand the history can be checked against the table's
own log export (``apai.data.pokernow``).

Seats: PokerNow has up to 10 fixed chairs. Agents expect seats 0..n-1, so
the players dealt into a hand are numbered 0..n-1 clockwise by chair, and
the tracker maps back and forth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from apai.core.types import (
    ActionKind,
    ActionRecord,
    HandHistory,
    LegalActions,
    Observation,
    PlayerView,
    Street,
)
from apai.live.snapshot import TableSnapshot

_STREET_BY_BOARD = {0: Street.PREFLOP, 3: Street.FLOP, 4: Street.TURN, 5: Street.RIVER}


class TrackerError(RuntimeError):
    """The readings do not fit a legal sequence of actions."""


@dataclass
class _Hand:
    hand_id: str
    chairs: list[int]  # chair of compact seat i
    names: list[str]
    start_stacks: list[int]  # stack + bet at the first reading
    button: int  # compact seat
    small_blind: int
    big_blind: int
    hole_cards: tuple[str, ...]
    street: Street = Street.PREFLOP
    board: tuple[str, ...] = ()
    actions: list[ActionRecord] = field(default_factory=list)
    bets: list[int] = field(default_factory=list)  # this street, compact seat
    folded: list[bool] = field(default_factory=list)
    stacks: list[int] = field(default_factory=list)
    over: bool = False
    collected: int = 0  # chips from finished streets
    last_raise: int = 0  # size of the last full bet/raise this street
    to_act: int | None = None  # compact seat
    turn_acted: bool = False  # the player with the turn already acted on it


class HandTracker:
    def __init__(self, table_id: str = "pokernow") -> None:
        self.table_id = table_id
        self.hand: _Hand | None = None
        self._count = 0
        self._skip: tuple[str, ...] | None = None  # hole cards of a hand joined midway

    # ------------------------------------------------------------------ api
    def update(self, snap: TableSnapshot) -> list[ActionRecord]:
        """Feed one reading; returns the actions it revealed."""
        if self._is_new_hand(snap):
            if snap.hand_over or not snap.hole_cards or snap.hole_cards == self._skip:
                return []
            try:
                return self._start(snap)
            except TrackerError:
                # joined in the middle of a hand: wait for the next one
                self.hand, self._skip = None, snap.hole_cards
                return []
        h = self.hand
        if h is None or h.over:
            return []
        new: list[ActionRecord] = []
        street = _STREET_BY_BOARD.get(len(snap.board))
        if street is None:
            raise TrackerError(f"board of {len(snap.board)} cards")
        if street is not h.street:
            # finish the old street with whatever the reading still shows of it,
            # then close any checks that ended it
            new += self._close_street(snap)
            self._advance(street, snap.board)
        elif sum(h.bets) and all(snap.seat(c).bet == 0 for c in h.chairs):
            # bets pulled into the pot without a new card: all-in run-out or hand end
            h.collected += sum(h.bets)
            h.bets = [0] * len(h.chairs)
        new += self._diff(snap)
        if snap.hand_over:
            h.over = True
        self._set_turn(snap)
        return new

    def observation(self, snap: TableSnapshot) -> Observation:
        h = self.hand
        if h is None:
            raise TrackerError("no hand in progress")
        me = self._seat(snap.my_seat)
        players = tuple(
            PlayerView(
                seat=i,
                name=h.names[i],
                stack=h.stacks[i],
                street_bet=h.bets[i],
                folded=h.folded[i],
                all_in=h.stacks[i] == 0 and not h.folded[i],
            )
            for i in range(len(h.chairs))
        )
        return Observation(
            hand_id=h.hand_id,
            seat=me,
            hole_cards=h.hole_cards,
            board=h.board,
            street=h.street,
            pot=h.collected + sum(h.bets),
            players=players,
            button=h.button,
            small_blind=h.small_blind,
            big_blind=h.big_blind,
            actions=tuple(h.actions),
            legal=self.legal(me),
        )

    def legal(self, seat: int) -> LegalActions:
        h = self.hand
        assert h is not None
        top = max(h.bets)
        call = min(top - h.bets[seat], h.stacks[seat])
        all_in_to = h.bets[seat] + h.stacks[seat]
        others_can_act = any(not h.folded[i] and h.stacks[i] > 0 for i in range(len(h.chairs)) if i != seat)
        can_raise = all_in_to > top and others_can_act
        min_to = top + max(h.last_raise, h.big_blind)
        return LegalActions(
            can_fold=call > 0,
            can_check=call == 0,
            call_amount=call,
            min_raise_to=min(min_to, all_in_to) if can_raise else None,
            max_raise_to=all_in_to if can_raise else None,
            facing_bet=top > 0,
        )

    def history(self) -> HandHistory | None:
        """Public history of the current (or just finished) hand: no hole cards at all,
        so it is safe to feed to opponent models. Payoffs are unknown here (empty)."""
        h = self.hand
        if h is None:
            return None
        return HandHistory(
            hand_id=h.hand_id,
            table_id=self.table_id,
            deck_seed=None,
            players=list(h.names),
            button=h.button,
            small_blind=h.small_blind,
            big_blind=h.big_blind,
            starting_stacks=list(h.start_stacks),
            hole_cards={},
            board=list(h.board),
            actions=list(h.actions),
        )

    @property
    def hand_finished(self) -> bool:
        return self.hand is not None and self.hand.over

    def seat_of_chair(self, chair: int) -> int:
        return self._seat(chair)

    # ------------------------------------------------------------ internals
    def _seat(self, chair: int) -> int:
        assert self.hand is not None
        try:
            return self.hand.chairs.index(chair)
        except ValueError:
            raise TrackerError(f"chair {chair} is not in this hand") from None

    def _is_new_hand(self, snap: TableSnapshot) -> bool:
        h = self.hand
        if h is None:
            return True
        if h.over and not snap.hand_over and not snap.board:
            return True
        if snap.hand_number is not None:
            return h.hand_id != self._hand_id(snap)
        return snap.hole_cards != h.hole_cards or len(snap.board) < len(h.board)

    def _hand_id(self, snap: TableSnapshot) -> str:
        if snap.hand_number is not None:
            return f"{self.table_id}-{snap.hand_number}"
        return f"{self.table_id}-n{self._count}"

    def _start(self, snap: TableSnapshot) -> list[ActionRecord]:
        if snap.board:
            raise TrackerError("first reading of a hand must be preflop")
        self._count += 1
        dealt = sorted((s for s in snap.seats if s.in_hand), key=lambda s: s.seat)
        if len(dealt) < 2:
            raise TrackerError("fewer than two players dealt in")
        chairs = [s.seat for s in dealt]
        h = _Hand(
            hand_id=self._hand_id(snap),
            chairs=chairs,
            names=[s.name for s in dealt],
            start_stacks=[s.stack + s.bet for s in dealt],
            button=chairs.index(snap.button),
            small_blind=snap.small_blind,
            big_blind=snap.big_blind,
            hole_cards=snap.hole_cards,
        )
        n = len(chairs)
        h.bets = [0] * n
        h.folded = [False] * n
        h.stacks = list(h.start_stacks)
        self.hand = h
        # blinds: heads-up the button posts the small blind
        sb = h.button if n == 2 else (h.button + 1) % n
        bb = (sb + 1) % n
        out = []
        for seat, kind in ((sb, ActionKind.POST_SB), (bb, ActionKind.POST_BB)):
            amount = dealt[seat].bet
            if amount <= 0:
                raise TrackerError(f"blind not posted by chair {chairs[seat]}")
            out.append(self._put(seat, kind, amount))
        h.last_raise = h.big_blind
        # anything else already in (a fast first action) is a normal diff
        out += self._diff(snap)
        self._set_turn(snap)
        return out

    def _set_turn(self, snap: TableSnapshot) -> None:
        h = self.hand
        assert h is not None
        new = self._seat(snap.to_act) if snap.to_act is not None else None
        if new != h.to_act:
            h.to_act, h.turn_acted = new, False

    def _put(self, seat: int, kind: ActionKind, delta: int) -> ActionRecord:
        h = self.hand
        assert h is not None
        if delta > h.stacks[seat]:
            raise TrackerError(f"seat {seat} put in {delta} with {h.stacks[seat]} behind")
        h.stacks[seat] -= delta
        h.bets[seat] += delta
        rec = ActionRecord(
            street=h.street,
            seat=seat,
            kind=kind,
            amount=delta,
            to_amount=h.bets[seat],
            all_in=h.stacks[seat] == 0,
        )
        h.actions.append(rec)
        if seat == h.to_act and kind not in (ActionKind.POST_SB, ActionKind.POST_BB):
            h.turn_acted = True
        return rec

    def _order(self, start: int | None) -> list[int]:
        h = self.hand
        assert h is not None
        n = len(h.chairs)
        s = 0 if start is None else start
        return [(s + k) % n for k in range(n)]

    def _diff(self, snap: TableSnapshot) -> list[ActionRecord]:
        h = self.hand
        assert h is not None
        out: list[ActionRecord] = []
        acted: set[int] = set()
        for seat in self._order(h.to_act):
            cur = snap.seat(h.chairs[seat])
            delta = cur.bet - h.bets[seat]
            if delta < 0:
                raise TrackerError(f"bet of seat {seat} went down within a street")
            if delta > 0:
                top = max(h.bets)
                new_to = cur.bet
                if new_to <= top:
                    kind = ActionKind.CALL
                elif top == 0:
                    kind = ActionKind.BET
                else:
                    kind = ActionKind.RAISE
                if kind is not ActionKind.CALL:
                    h.last_raise = max(h.last_raise, new_to - top) if top else new_to
                out.append(self._put(seat, kind, delta))
                acted.add(seat)
            elif cur.folded and not h.folded[seat]:
                h.folded[seat] = True
                out.append(self._record(seat, ActionKind.FOLD))
                acted.add(seat)
        # the turn moved on without a visible change by the player who had it
        if h.to_act is not None and not h.turn_acted and h.to_act not in acted and snap.to_act is not None:
            new_to = self._seat(snap.to_act)
            if new_to != h.to_act and self._can_check(h.to_act):
                out.append(self._record(h.to_act, ActionKind.CHECK))
        return out

    def _can_check(self, seat: int) -> bool:
        h = self.hand
        assert h is not None
        return not h.folded[seat] and h.stacks[seat] > 0 and h.bets[seat] == max(h.bets)

    def _record(self, seat: int, kind: ActionKind) -> ActionRecord:
        h = self.hand
        assert h is not None
        rec = ActionRecord(street=h.street, seat=seat, kind=kind, amount=0, to_amount=h.bets[seat])
        h.actions.append(rec)
        if seat == h.to_act:
            h.turn_acted = True
        return rec

    def _close_street(self, snap: TableSnapshot) -> list[ActionRecord]:
        """The board grew: the old street is over.

        Bets on the new reading already belong to the new street, so only the
        turn holder's closing check (e.g. big blind's option, or the second
        check postflop) can be inferred here.
        """
        h = self.hand
        assert h is not None
        out = []
        if h.to_act is not None and not h.turn_acted and self._can_check(h.to_act):
            # the street can only end on a check if everybody matched
            live = [i for i in range(len(h.chairs)) if not h.folded[i]]
            if all(h.bets[i] == max(h.bets) or h.stacks[i] == 0 for i in live):
                out.append(self._record(h.to_act, ActionKind.CHECK))
        return out

    def _advance(self, street: Street, board: tuple[str, ...]) -> None:
        h = self.hand
        assert h is not None
        h.collected += sum(h.bets)
        h.bets = [0] * len(h.chairs)
        h.street = street
        h.board = board
        h.last_raise = 0
        h.turn_acted = False
        n = len(h.chairs)
        # postflop the first live player after the button acts first
        h.to_act = None
        for k in range(1, n + 1):
            s = (h.button + k) % n
            if not h.folded[s] and h.stacks[s] > 0:
                h.to_act = s
                break

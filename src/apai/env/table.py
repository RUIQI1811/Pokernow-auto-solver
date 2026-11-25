"""No-limit hold'em table for 2-9 players, built on PokerKit.

PokerKit is the rules ground truth (side pots, short all-ins, min-raise
rules). This module only translates between PokerKit's player indices and
our fixed seats, feeds agents an ``Observation`` that holds nothing they
could not see at a real table, and records a ``HandHistory``.

PokerKit orders players from the small blind (index 0) to the button
(index n-1); heads-up, index 0 is the big blind and index 1 the button,
which posts the small blind. In both cases pokerkit index ``i`` is our seat
``(button + 1 + i) % n``.
"""

from __future__ import annotations

import random
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pokerkit import Automation, Card, Deck, NoLimitTexasHoldem
from pokerkit.state import (
    BlindOrStraddlePosting,
    CheckingOrCalling,
    CompletionBettingOrRaisingTo,
    Folding,
    HoleCardsShowingOrMucking,
)

from apai.core.types import (
    Action,
    ActionKind,
    ActionRecord,
    HandHistory,
    LegalActions,
    Observation,
    PlayerView,
    Street,
)

_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


class Agent(Protocol):
    name: str

    def act(self, obs: Observation) -> Action: ...


class IllegalActionError(ValueError):
    pass


@dataclass
class TableConfig:
    n_players: int = 6
    small_blind: int = 1
    big_blind: int = 2
    starting_stack: int = 200
    # "reset": every hand starts from starting_stack (standard for bot evaluation, keeps
    #          bb/100 comparable). "persistent": stacks carry over; a busted player rebuys.
    stack_mode: str = "reset"
    starting_stacks: list[int] | None = None  # per-seat override, used for the first hand
    strict: bool = True  # raise on illegal agent actions instead of correcting them
    table_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def __post_init__(self) -> None:
        if not 2 <= self.n_players <= 9:
            raise ValueError("n_players must be between 2 and 9")
        if self.stack_mode not in ("reset", "persistent"):
            raise ValueError("stack_mode must be 'reset' or 'persistent'")
        if self.starting_stacks is not None and len(self.starting_stacks) != self.n_players:
            raise ValueError("starting_stacks needs one entry per seat")


def shuffled_deck(seed: int) -> list[Card]:
    deck = list(Deck.STANDARD)
    random.Random(seed).shuffle(deck)
    return deck


class Table:
    """Plays hands between agents. Seats are fixed; the button moves one seat per hand."""

    def __init__(self, config: TableConfig) -> None:
        self.config = config
        n = config.n_players
        self.stacks = list(config.starting_stacks or [config.starting_stack] * n)
        self.button = 0
        self.hands_played = 0

    # ---------------------------------------------------------------- public
    def play_hand(
        self,
        agents: Sequence[Agent],
        deck_seed: int | None = None,
        button: int | None = None,
        deck: Sequence[str] | None = None,
    ) -> HandHistory:
        """Play one hand. ``agents[s]`` sits in seat ``s``.

        ``deck`` (card strings, top first) overrides the seeded shuffle; used by tests.
        Cards are dealt PokerKit-style: one card at a time starting left of the
        button, then burn + board.
        """
        cfg = self.config
        n = cfg.n_players
        if len(agents) != n:
            raise ValueError(f"need {n} agents, got {len(agents)}")
        if button is not None:
            self.button = button % n
        if deck_seed is None:
            deck_seed = random.randrange(2**31)

        if cfg.stack_mode == "reset" and self.hands_played > 0:
            self.stacks = [cfg.starting_stack] * n
        for s in range(n):
            if self.stacks[s] <= 0:  # rebuy busted players
                self.stacks[s] = cfg.starting_stack

        seat_of = [(self.button + 1 + i) % n for i in range(n)]  # pokerkit index -> seat
        idx_of = {s: i for i, s in enumerate(seat_of)}
        start = [self.stacks[s] for s in range(n)]

        state = NoLimitTexasHoldem.create_state(
            _AUTOMATIONS,
            False,  # ante trimming
            0,  # antes
            (cfg.small_blind, cfg.big_blind),
            cfg.big_blind,  # min bet
            tuple(start[seat_of[i]] for i in range(n)),
            n,
        )
        cards = [Card.parse(c).__next__() for c in deck] if deck is not None else shuffled_deck(deck_seed)
        state.deck_cards = deque(cards)

        history = HandHistory(
            hand_id=uuid.uuid4().hex[:12],
            table_id=cfg.table_id,
            deck_seed=None if deck is not None else deck_seed,
            players=[a.name for a in agents],
            button=self.button,
            small_blind=cfg.small_blind,
            big_blind=cfg.big_blind,
            starting_stacks=start,
            hole_cards={},
            board=[],
        )
        # blinds were posted by the automation when the state was created
        sb_index = 1 if n == 2 else 0
        for op in state.operations:
            if isinstance(op, BlindOrStraddlePosting):
                kind = ActionKind.POST_SB if op.player_index == sb_index else ActionKind.POST_BB
                history.actions.append(
                    ActionRecord(
                        Street.PREFLOP,
                        seat_of[op.player_index],
                        kind,
                        op.amount,
                        op.amount,
                        all_in=state.stacks[op.player_index] == 0,
                    )
                )

        self._deal(state)
        history.hole_cards = {seat_of[i]: tuple(str_card(c) for c in state.hole_cards[i]) for i in range(n)}

        while state.status and state.actor_index is not None:
            i = state.actor_index
            seat = seat_of[i]
            obs = self._observation(state, history, seat, seat_of)
            action = agents[seat].act(obs)
            self._apply(state, history, action, obs, seat, i)
            self._deal(state)

        # bookkeeping after the hand
        history.board = [str_card(b[0]) for b in state.board_cards]
        for op in state.operations:
            if isinstance(op, HoleCardsShowingOrMucking) and op.hole_cards:
                history.shown[seat_of[op.player_index]] = tuple(str_card(c) for c in op.hole_cards)
        final = [state.stacks[idx_of[s]] for s in range(n)]
        history.payoffs = [final[s] - start[s] for s in range(n)]
        if sum(history.payoffs) != 0:
            raise RuntimeError(f"chips not conserved: {history.payoffs}")

        self.stacks = final
        self.button = (self.button + 1) % n
        self.hands_played += 1
        return history

    # -------------------------------------------------------------- internals
    @staticmethod
    def _deal(state) -> None:
        while state.can_deal_hole():
            state.deal_hole()
        while state.can_deal_board():
            state.deal_board()

    def _legal(self, state) -> LegalActions:
        can_raise = state.can_complete_bet_or_raise_to()
        call = state.checking_or_calling_amount or 0
        return LegalActions(
            can_fold=state.can_fold(),
            can_check=call == 0,
            call_amount=call,
            min_raise_to=state.min_completion_betting_or_raising_to_amount if can_raise else None,
            max_raise_to=state.max_completion_betting_or_raising_to_amount if can_raise else None,
            facing_bet=max(state.bets) > 0,
        )

    def _observation(self, state, history: HandHistory, seat: int, seat_of: list[int]) -> Observation:
        cfg = self.config
        n = cfg.n_players
        players = []
        for i in range(n):
            s = seat_of[i]
            players.append(
                PlayerView(
                    seat=s,
                    name=history.players[s],
                    stack=state.stacks[i],
                    street_bet=state.bets[i],
                    folded=not state.statuses[i],
                    all_in=state.statuses[i] and state.stacks[i] == 0,
                )
            )
        players.sort(key=lambda p: p.seat)
        idx = seat_of.index(seat)
        return Observation(
            hand_id=history.hand_id,
            seat=seat,
            hole_cards=tuple(str_card(c) for c in state.hole_cards[idx]),
            board=tuple(str_card(b[0]) for b in state.board_cards),
            street=Street.from_index(state.street_index),
            pot=sum(history.starting_stacks) - sum(state.stacks),
            players=tuple(players),
            button=history.button,
            small_blind=cfg.small_blind,
            big_blind=cfg.big_blind,
            actions=tuple(history.actions),
            legal=self._legal(state),
        )

    def _apply(
        self, state, history: HandHistory, action: Action, obs: Observation, seat: int, i: int
    ) -> None:
        legal = obs.legal
        action = self._validate(action, legal)
        street = Street.from_index(state.street_index)
        # Read amounts from the operation itself: when an action ends the hand, PokerKit
        # pushes the pot right away and the stack already includes the winnings.
        stack_before = state.stacks[i]
        bet_before = state.bets[i]
        if action.kind is ActionKind.FOLD:
            op = state.fold()
            assert isinstance(op, Folding)
            kind, delta = ActionKind.FOLD, 0
        elif action.kind in (ActionKind.CHECK, ActionKind.CALL):
            op = state.check_or_call()
            assert isinstance(op, CheckingOrCalling)
            kind = ActionKind.CHECK if legal.call_amount == 0 else ActionKind.CALL
            delta = op.amount
        else:
            op = state.complete_bet_or_raise_to(action.amount)
            assert isinstance(op, CompletionBettingOrRaisingTo)
            kind = ActionKind.RAISE if legal.facing_bet else ActionKind.BET
            delta = op.amount - bet_before
        history.actions.append(
            ActionRecord(
                street, seat, kind, delta, bet_before + delta, all_in=delta > 0 and delta == stack_before
            )
        )

    def _validate(self, action: Action, legal: LegalActions) -> Action:
        k = action.kind
        problem = None
        if k is ActionKind.FOLD:
            if not legal.can_fold:  # folding when you can check: treat as check
                problem = "fold when check is free"
                fixed = Action.check()
            else:
                return action
        elif k is ActionKind.CHECK:
            if legal.can_check:
                return action
            problem, fixed = "check facing a bet", Action.fold()
        elif k is ActionKind.CALL:
            return action  # check_or_call is always legal while acting
        elif k in (ActionKind.BET, ActionKind.RAISE):
            if legal.min_raise_to is None:
                problem, fixed = "raise not allowed", Action.call()
            elif action.amount is None:
                problem, fixed = "raise without amount", Action.raise_to(legal.min_raise_to)
            else:
                amt = max(legal.min_raise_to, min(action.amount, legal.max_raise_to))
                if amt == action.amount:
                    return Action(k, amt)
                problem, fixed = (
                    f"raise to {action.amount} outside [{legal.min_raise_to}, {legal.max_raise_to}]",
                    Action(k, amt),
                )
        else:
            problem, fixed = f"agents cannot {k.value}", Action.fold()
        if self.config.strict:
            raise IllegalActionError(problem)
        return fixed


def str_card(c: Card) -> str:
    return f"{c.rank}{c.suit}"

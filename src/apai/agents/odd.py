"""Heads-up bots with habits of their own, to test whether a read can learn a style it has never met.

A bot starts as some person (the network of :mod:`apai.modeling.trained_read`, a random vector) and gets one to six random habits: it
folds, calls or bets too much or too little overall, on one street, in one position, against big bets, with strong or with
weak hands, on certain boards; half of them also love one bet size. Habits come from a wide distribution, so many of these
players do things that no person in the data does. ``odd7`` is always the same player. ``shift7`` turns into a different one
every ``SHIFT`` hands.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from apai.agents.trained_gto import line_of
from apai.core.types import Action, ActionKind, Observation
from apai.eval.card_tables import combo
from apai.modeling.line_state import (
    ALL_IN,
    FIRST_SIZE,
    FOLD,
    PASSIVE,
    RUNOUTS,
    LineState,
    board_strength,
    preflop_features,
    with_strength,
)
from apai.modeling.trained_read import TrainedRead

SHIFT = 250
_SIZES = (0.3, 0.5, 0.75, 1.0, 1.7, 3.0)  # share of the pot of each size class
_FACTS = 17


@lru_cache(maxsize=2)
def _model(start: str) -> TrainedRead:
    return TrainedRead.starting_at(start)


class Habits:
    def __init__(self, seed: int, base: str = "people") -> None:
        rng = np.random.default_rng([seed, 14])
        self.seed, self.model = seed, _model(base)
        self.person = rng.normal(size=self.model.dim) if base == "people" else self.model.start.z
        self.bend = np.zeros((3, _FACTS))  # what is added to the scores of fold, check or call, and bet
        for _ in range(rng.integers(1, 7)):
            fact = rng.integers(_FACTS) if rng.random() < 0.8 else 0
            self.bend[rng.integers(3), fact] += 1.3 * rng.standard_t(4)
        self.steady = np.exp(rng.normal(0, 0.3))  # above 1: always the same play with the same hand
        self.size, self.size_love = rng.uniform(0, 7), rng.exponential(0.4) if rng.random() < 0.5 else 0.0

    def chances(self, state: LineState, hands: np.ndarray) -> np.ndarray:
        """(hands, action classes) the chance of every action class with each of these hands."""
        pre = preflop_features()[hands]
        if state.street:
            now = board_strength(state.board, RUNOUTS)[hands]
            features, strength, spread = with_strength(pre, now), now[:, 0], now[:, 1]
        else:
            features, strength = np.hstack([pre, np.zeros((len(pre), 4), np.float32)]), pre[:, 5]
            spread = np.zeros(len(pre))
        x = np.concatenate([state.features(), self.person]).astype(np.float32)[None]
        out = self.model.logits(x, (features @ self.model.w["b.weight"].T)[None])[0][0].astype(float)
        fold, passive, bet = self.bend @ self._facts(state, strength, spread)  # each (hands,)
        out = out * self.steady
        out[:, FOLD] += fold
        out[:, PASSIVE] += passive
        out[:, FIRST_SIZE:] += bet[:, None] - self.size_love * (np.arange(ALL_IN - 1) - self.size) ** 2
        out = np.where(state.legal(), out, -np.inf)
        out = np.exp(out - out.max(axis=1, keepdims=True))
        return out / out.sum(axis=1, keepdims=True)

    @staticmethod
    def _facts(s: LineState, strength: np.ndarray, spread: np.ndarray) -> np.ndarray:
        """(facts, hands) what the habits can depend on."""
        faced = s.to_call > 0
        size = min(s.to_call / max(s.pot - s.to_call, 1e-9), 4) / 2 if s.street or s.raises else 0
        board = s.features()[-7:]
        led = s.street > 0 and s.bet_by[s.street - 1][s.actor] > 0
        public = [1, *(s.street == k for k in range(4)), s.actor == s.button, faced, size, s.raises >= 2]
        public += [board[0] + 1.5 * board[1] + board[2], board[3], led]
        good = 2 * strength - 1
        hand = [good, strength > 0.85, strength < 0.35, good * faced, 4 * spread]
        return np.array([np.full(len(strength), float(x)) for x in public] + hand, dtype=float)


class OddAgent:
    """``base``: what the habits are added to, a person ("people") or a GTO player ("gto"). A bot that shifts has to be told the
    number of every hand (:meth:`new_hand`)."""

    def __init__(
        self,
        style: int,
        name: str | None = None,
        seed: int = 0,
        shifts: bool = False,
        base: str = "people",
    ) -> None:
        self.name = name or f"{'shift' if shifts else 'odd'}{style}"
        self.style, self.shifts, self.base = style, shifts, base
        self.rng = np.random.default_rng(seed)
        self.habits = Habits(style, base)

    def new_hand(self, number: int) -> None:
        if self.shifts:
            style = self.style + 1000 * (number // SHIFT)
            if style != self.habits.seed:
                self.habits = Habits(style, self.base)

    def act(self, obs: Observation) -> Action:
        state = line_of(obs)[0]
        chances = self.habits.chances(state, np.array([combo(obs.hole_cards)]))[0]
        return self.action(obs, state, int(self.rng.choice(len(chances), p=chances)))

    @staticmethod
    def action(obs: Observation, state: LineState, k: int) -> Action:
        """The action of class ``k`` in this situation; each size class has one size."""
        legal = obs.legal
        if k == FOLD:
            return Action.fold()
        if k == PASSIVE or legal.min_raise_to is None:
            return Action.check() if legal.can_check else Action.call()
        most = min(legal.max_raise_to, int(state.stack - state.start[obs.seat]))
        to = most
        if k != ALL_IN:
            top = max(p.street_bet for p in obs.players)
            to = round(top + _SIZES[k - FIRST_SIZE] * (state.pot + state.to_call))
        to = max(legal.min_raise_to, min(to, most))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)

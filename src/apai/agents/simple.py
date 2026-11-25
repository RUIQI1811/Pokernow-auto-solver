"""Trivial agents used for tests and sanity baselines."""

from __future__ import annotations

import random

from apai.core.types import Action, ActionKind, Observation


class RandomAgent:
    """Folds, calls or raises a random legal amount. Never folds when checking is free."""

    def __init__(self, name: str = "random", seed: int = 0, p_fold: float = 0.25, p_raise: float = 0.2):
        self.name = name
        self.rng = random.Random(seed)
        self.p_fold, self.p_raise = p_fold, p_raise

    def act(self, obs: Observation) -> Action:
        legal, x = obs.legal, self.rng.random()
        if legal.min_raise_to is not None and x < self.p_raise:
            kind = ActionKind.RAISE if legal.facing_bet else ActionKind.BET
            return Action(kind, self.rng.randint(legal.min_raise_to, legal.max_raise_to))
        if legal.call_amount > 0 and x < self.p_raise + self.p_fold:
            return Action.fold()
        return Action.call() if legal.call_amount > 0 else Action.check()


class CallingAgent:
    """Always checks or calls. Useful as a fixed reference opponent."""

    def __init__(self, name: str = "caller"):
        self.name = name

    def act(self, obs: Observation) -> Action:
        return Action.call() if obs.legal.call_amount > 0 else Action.check()

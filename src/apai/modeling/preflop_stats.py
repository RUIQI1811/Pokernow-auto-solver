"""Start a read from VPIP and PFR: two numbers about a player that are known before the first hand against him.

They come from his own hands, so they may move the read away from GTO. :func:`rates` is what the network expects the two
numbers to be for any player vector ``z``; :func:`told` finds the ``z`` whose rates fit the numbers he really has, held back
toward the start of the read as in :meth:`~apai.modeling.trained_read.TrainedRead.fit`. The numbers say which hands he plays
and next to nothing about his play after the flop, so only the odds for his range move.

Heads-up numbers only: at a table with more players everyone plays far fewer hands.
"""

from __future__ import annotations

import numpy as np

from apai.core.types import ActionKind
from apai.modeling.line_state import FIRST_SIZE, FOLD, PASSIVE, LineState, hand_features
from apai.modeling.trained_read import Belief, TrainedRead

MOST_HANDS = (
    100  # numbers from more hands than this count like this many: he may have played others differently
)
_OPEN, _OVER_LIMP = 5, 8  # chips at 1/2: a raise to 2.5 big blinds, and one to 4 over a limp


class PreflopRates:
    """How often a player puts no money in, only calls, or raises before the flop, heads-up against us at 100bb."""

    def __init__(self, model: TrainedRead) -> None:
        self.model = model
        hands = hand_features(())
        # hands that differ only by the names of the suits are played alike, so one of each is enough
        _, one, count = np.unique(hands, axis=0, return_index=True, return_counts=True)
        self.weight, self.hands = count / count.sum(), hands[one] @ model.w["b.weight"].T
        us = np.zeros(model.dim)  # we play GTO, which is z = 0
        self.first = LineState(0, 1, 2, 200)  # he has the button
        limped = self.first.play(ActionKind.CALL)
        self.we_raise = self.weight @ self.split(limped, us)[:, 2]
        self.raised = limped.play(ActionKind.RAISE, _OVER_LIMP)
        ours = LineState(1, 1, 2, 200)  # we have it
        self.we_fold, *play = self.weight @ self.split(ours, us)
        self.answers = list(
            zip(play, (ours.play(ActionKind.CALL), ours.play(ActionKind.RAISE, _OPEN)), strict=True)
        )

    def split(self, state: LineState, z: np.ndarray) -> np.ndarray:
        """(hands, 3) chance to fold, to check or call, to raise."""
        out, _ = self.model.logits(
            np.concatenate([state.features(), z]).astype(np.float32)[None], self.hands[None]
        )
        out = np.where(state.legal(), out[0], -np.inf)
        p = np.exp(out - out.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return np.stack([p[:, FOLD], p[:, PASSIVE], p[:, FIRST_SIZE:].sum(axis=1)], axis=1)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        first, later = self.split(self.first, z), self.split(self.raised, z)
        raises = self.weight @ (first[:, 2] + first[:, 1] * self.we_raise * later[:, 2])
        button = np.array([self.weight @ first[:, 0], 0, raises])
        button[1] = 1 - button.sum()
        blind = np.array([self.we_fold, 0, 0])
        for chance, state in self.answers:
            fold, call, bet = self.weight @ self.split(state, z)
            blind += chance * (
                np.array([fold, call, bet]) if state.to_call else np.array([fold + call, 0, bet])
            )
        return (button + blind) / 2


def told(model: TrainedRead, vpip: float, pfr: float, hands: int) -> tuple[Belief, float]:
    """The belief that these numbers (shares, 0 to 1) from ``hands`` heads-up hands leave, and the log odds they give that he
    does not play GTO before the flop."""
    from scipy.optimize import minimize

    if not 0 <= pfr <= vpip <= 1 or hands < 1:
        raise ValueError(f"not possible: VPIP {vpip:.0%}, PFR {pfr:.0%} over {hands} hands")
    rates, start = PreflopRates(model), model.start
    seen = np.array([1 - vpip, vpip - pfr, pfr]) * min(hands, MOST_HANDS)

    def loss(z: np.ndarray) -> float:
        away = z - start.z
        return -seen @ np.log(np.maximum(rates(z), 1e-6)) + 0.5 * away @ start.precision @ away

    z = minimize(loss, start.z, method="L-BFGS-B", options={"maxiter": 40, "eps": 1e-2}).x
    now = np.maximum(rates(z), 1e-6)
    slope = np.array([(rates(z + d) - rates(z - d)) / 0.2 for d in 0.1 * np.eye(model.dim)])
    odds = seen @ np.log(now / np.maximum(rates(start.z), 1e-6))
    return Belief(z, start.precision + (slope * seen.sum() / now) @ slope.T), float(odds)

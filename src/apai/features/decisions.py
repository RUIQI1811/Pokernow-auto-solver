"""Decision points of a public hand history, for action-probability models.

Each voluntary action becomes ``(player, context, label)``:

* label: 0 fold, 1 check or call, 2 bet or raise;
* context: (street, position, raises already made on this street capped at 3,
  size faced as a share of the pot: 0 nothing, 1 up to 1/2, 2 up to 1, 3 more,
  whether the player was the last aggressor of the previous street).

Only public information goes in: actions, amounts and positions.
"""

from __future__ import annotations

from apai.core.types import ActionKind, HandHistory, Street
from apai.features.events import positions

FOLD, PASSIVE, AGGRESSIVE = 0, 1, 2
_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)

Context = tuple[str, str, int, int, bool]


def _size_bucket(to_call: float, pot: float) -> int:
    if to_call <= 0:
        return 0
    r = to_call / max(pot - to_call, 1)  # roughly the bet as a share of the pot before it
    return 1 if r <= 0.5 else 2 if r <= 1.0 else 3


def decision_points(hist: HandHistory) -> list[tuple[str, Context, int]]:
    pos = positions(hist.n_players, hist.button)
    out = []
    pot = 0
    street = None
    street_bet: dict[int, int] = {}
    raises = 0
    aggressor_prev = None
    aggressor_cur = None
    for a in hist.actions:
        if a.street is not street:
            if street is not None:
                aggressor_prev = aggressor_cur
            street, street_bet, raises = a.street, {}, 0
            aggressor_cur = None
        if a.kind in _POSTS:
            pot += a.amount
            street_bet[a.seat] = street_bet.get(a.seat, 0) + a.amount
            continue
        top = max(street_bet.values(), default=0)
        to_call = top - street_bet.get(a.seat, 0)
        ctx = (
            a.street.value,
            pos[a.seat],
            min(raises, 3),
            _size_bucket(to_call, pot),
            a.street is not Street.PREFLOP and aggressor_prev == a.seat,
        )
        label = (
            FOLD
            if a.kind is ActionKind.FOLD
            else AGGRESSIVE
            if a.kind in (ActionKind.BET, ActionKind.RAISE)
            else PASSIVE
        )
        out.append((hist.players[a.seat], ctx, label))
        pot += a.amount
        street_bet[a.seat] = street_bet.get(a.seat, 0) + a.amount
        if label == AGGRESSIVE:
            raises += 1
            aggressor_cur = a.seat
    return out

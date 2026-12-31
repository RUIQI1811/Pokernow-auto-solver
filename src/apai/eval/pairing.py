"""Are two finished runs a fair pair? Used by the compare scripts.

A paired difference only means something when both arms were dealt the same cards at the
same stacks against the same bots. The files do not stop you from comparing others: a run
that is still going, or a lineup whose name stayed while its bots changed, gives a number too.
"""

from __future__ import annotations

from typing import Any

# what both arms of a pair share; everything else may be the change under test
SHARED_SETTINGS = ("seed", "stack", "hand_seeds", "no_hand_seeds", "human_v3")


class NotAPair(ValueError):
    pass


def check_settings(a: dict[str, Any], b: dict[str, Any], what: str) -> None:
    """``a`` and ``b`` are the reports' "settings"; a key an older report lacks is not checked."""
    diff = [f"{k} {a[k]} vs {b[k]}" for k in SHARED_SETTINGS if k in a and k in b and a[k] != b[k]]
    if diff:
        raise NotAPair(f"{what}: the two arms were not played the same way ({', '.join(diff)})")


def check_complete(n_a: int, n_b: int, n_common: int, what: str, allow_partial: bool) -> None:
    """Every hand (or deck) of one arm is in the other, unless a partial look is asked for."""
    if n_common == 0:
        raise NotAPair(f"{what}: no hands in common")
    if not allow_partial and not n_a == n_b == n_common:
        raise NotAPair(
            f"{what}: A has {n_a}, B has {n_b}, {n_common} in common: is a run unfinished? "
            "Pass --allow-partial for an early look; a decision needs both arms complete"
        )

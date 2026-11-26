"""Per-hand opportunity / success events for player statistics.

Every statistic is split into "had the chance" and "did it", so each one is a
binomial count that can be updated with Bayes' rule and summed over any time
window. Only public information is used: the function refuses a history that
still contains unshown hole cards.

Implemented so far (Phase 4 prototype): VPIP, PFR, 3-Bet, Fold to flop C-Bet.
"""

from __future__ import annotations

from dataclasses import dataclass

from apai.core.types import ActionKind, HandHistory, Street

STATS = ("vpip", "pfr", "three_bet", "fold_to_cbet")


@dataclass(frozen=True)
class StatEvent:
    hand_id: str
    player: str
    stat: str
    hit: bool


def hand_events(hist: HandHistory) -> list[StatEvent]:
    """Events for every player in one hand. ``hist`` must be a public view."""
    if any(seat not in hist.shown for seat in hist.hole_cards):
        raise ValueError("hand_events needs HandHistory.public_view(): it contains unshown hole cards")
    out: list[StatEvent] = []

    def emit(seat: int, stat: str, hit: bool) -> None:
        out.append(StatEvent(hist.hand_id, hist.players[seat], stat, hit))

    pre = [a for a in hist.actions if a.street is Street.PREFLOP and a.kind not in _POSTS]

    # VPIP / PFR: every seat dealt in
    for seat in range(hist.n_players):
        mine = [a.kind for a in pre if a.seat == seat]
        emit(seat, "vpip", any(k in (ActionKind.CALL, ActionKind.RAISE) for k in mine))
        emit(seat, "pfr", ActionKind.RAISE in mine)

    # 3-Bet: first decision of a player facing exactly one raise (not their own)
    raises, seen, last_raiser = 0, set(), None
    for a in pre:
        if raises == 1 and a.seat != last_raiser and a.seat not in seen:
            seen.add(a.seat)
            emit(a.seat, "three_bet", a.kind is ActionKind.RAISE)
        if a.kind is ActionKind.RAISE:
            raises += 1
            last_raiser = a.seat

    # Fold to flop C-Bet: the preflop aggressor makes the first flop bet
    if last_raiser is not None:
        flop = [a for a in hist.actions if a.street is Street.FLOP]
        first_bet = next((i for i, a in enumerate(flop) if a.kind is ActionKind.BET), None)
        if first_bet is not None and flop[first_bet].seat == last_raiser:
            answered = set()
            for a in flop[first_bet + 1 :]:
                if a.kind is ActionKind.RAISE:
                    if a.seat not in answered:
                        emit(a.seat, "fold_to_cbet", False)
                    break  # later decisions face a raise, not the c-bet
                if a.seat != last_raiser and a.seat not in answered:
                    answered.add(a.seat)
                    emit(a.seat, "fold_to_cbet", a.kind is ActionKind.FOLD)
    return out


_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)

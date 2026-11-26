"""Per-hand opportunity / success events for player statistics.

Every statistic is split into "had the chance" and "did it", so each one is a
binomial count that can be updated with Bayes' rule and summed over any time
window. Only public information is used: the function refuses a history that
still contains unshown hole cards.

Preflop statistics are split by position (``stat@POS``) because they depend on
it strongly: a heads-up big blind's VPIP mostly reflects what the button did.
Positions: heads-up BTN (also the small blind) and BB; 3+ players BTN, SB, BB,
CO, HJ and EP for everything earlier. Postflop statistics are pooled.

Statistic names (``events_of`` returns one event per chance):

* ``vpip@P``, ``pfr@P``: every hand.
* ``open@P`` / ``limp@P``: first in, unopened pot: raise / call.
* ``iso@P``: facing limps only: raise.
* ``defend@P`` / ``three_bet@P``: facing exactly one raise (first time): continue / re-raise.
* ``fold_to_3bet@P``: own raise was re-raised (first time facing it): fold.
* ``four_bet@P``: facing exactly two raises (first time): re-raise.
* ``cbet_flop`` / ``cbet_turn``: last aggressor of the previous street, nobody bet yet: bet.
* ``fold_to_cbet_flop`` / ``fold_to_cbet_turn``: facing that c-bet (first time): fold.
* ``afq_flop`` / ``afq_turn`` / ``afq_river``: every bet, raise, call or fold: aggressive.
* ``check_raise_flop`` / ``check_raise_turn``: checked, then faced a bet on the street: raise.
* ``big_bet``: every postflop bet: more than 75% of the pot.
* ``wtsd``: saw the flop: reached showdown. ``wsd``: reached showdown: won chips.
"""

from __future__ import annotations

from dataclasses import dataclass

from apai.core.types import ActionKind, ActionRecord, HandHistory, Street

AGGRESSIVE = (ActionKind.BET, ActionKind.RAISE)
_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)
_POSTFLOP = (Street.FLOP, Street.TURN, Street.RIVER)


@dataclass(frozen=True)
class StatEvent:
    hand_id: str
    player: str
    stat: str
    hit: bool


def positions(n_players: int, button: int) -> dict[int, str]:
    if n_players == 2:
        return {button: "BTN", (button + 1) % 2: "BB"}
    out = {button: "BTN", (button + 1) % n_players: "SB", (button + 2) % n_players: "BB"}
    for back, name in ((1, "CO"), (2, "HJ")):
        seat = (button - back) % n_players
        out.setdefault(seat, name)
    for s in range(n_players):
        out.setdefault(s, "EP")
    return out


def hand_events(hist: HandHistory) -> list[StatEvent]:
    """Events for every player in one hand. ``hist`` must be a public view."""
    if any(seat not in hist.shown for seat in hist.hole_cards):
        raise ValueError("hand_events needs HandHistory.public_view(): it contains unshown hole cards")
    out: list[StatEvent] = []
    pos = positions(hist.n_players, hist.button)

    def emit(seat: int, stat: str, hit: bool, by_pos: bool = False) -> None:
        name = f"{stat}@{pos[seat]}" if by_pos else stat
        out.append(StatEvent(hist.hand_id, hist.players[seat], name, bool(hit)))

    pre = [a for a in hist.actions if a.street is Street.PREFLOP and a.kind not in _POSTS]
    _preflop(hist, pre, emit)
    aggressor = _last_raiser(pre)
    _postflop(hist, aggressor, emit)
    return out


def _last_raiser(actions: list[ActionRecord]) -> int | None:
    seat = None
    for a in actions:
        if a.kind in AGGRESSIVE:
            seat = a.seat
    return seat


def _preflop(hist: HandHistory, pre: list[ActionRecord], emit) -> None:
    for seat in range(hist.n_players):
        mine = [a.kind for a in pre if a.seat == seat]
        emit(seat, "vpip", any(k in (ActionKind.CALL, ActionKind.RAISE) for k in mine), True)
        emit(seat, "pfr", ActionKind.RAISE in mine, True)

    raises, limps, raisers = 0, 0, []
    first_at: dict[tuple[int, int], bool] = {}  # (seat, raises faced) already counted
    for a in pre:
        seat, faced = a.seat, raises
        key = (seat, faced)
        if key not in first_at:
            first_at[key] = True
            if faced == 0 and limps == 0:
                emit(seat, "open", a.kind is ActionKind.RAISE, True)
                emit(seat, "limp", a.kind is ActionKind.CALL, True)
            elif faced == 0 and a.kind is not ActionKind.CHECK:
                emit(seat, "iso", a.kind is ActionKind.RAISE, True)
            elif faced == 0:  # big blind checking behind limps
                emit(seat, "iso", False, True)
            elif faced == 1 and raisers[-1] != seat:
                emit(seat, "defend", a.kind is not ActionKind.FOLD, True)
                emit(seat, "three_bet", a.kind is ActionKind.RAISE, True)
            elif faced == 2 and raisers[-1] != seat:
                emit(seat, "four_bet", a.kind is ActionKind.RAISE, True)
                if seat == raisers[0]:
                    emit(seat, "fold_to_3bet", a.kind is ActionKind.FOLD, True)
        if a.kind is ActionKind.RAISE:
            raises += 1
            raisers.append(seat)
        elif a.kind is ActionKind.CALL and raises == 0:
            limps += 1


def _postflop(hist: HandHistory, aggressor: int | None, emit) -> None:
    pot = sum(a.amount for a in hist.actions if a.street is Street.PREFLOP)
    saw_flop = set()
    for street in _POSTFLOP:
        acts = [a for a in hist.actions if a.street is street]
        if not acts:
            break
        if street is Street.FLOP:
            saw_flop = {a.seat for a in acts}
        tag = street.value
        # c-bet by last aggressor of the previous street
        if street in (Street.FLOP, Street.TURN) and aggressor is not None:
            first_bet = next((i for i, a in enumerate(acts) if a.kind is ActionKind.BET), None)
            before = acts if first_bet is None else acts[:first_bet]
            if any(a.seat == aggressor for a in before) or (
                first_bet is not None and acts[first_bet].seat == aggressor
            ):
                did = first_bet is not None and acts[first_bet].seat == aggressor
                emit(aggressor, f"cbet_{tag}", did)
                if did:
                    answered = set()
                    for a in acts[first_bet + 1 :]:
                        if a.kind is ActionKind.RAISE:
                            if a.seat not in answered:
                                emit(a.seat, f"fold_to_cbet_{tag}", False)
                            break
                        if a.seat != aggressor and a.seat not in answered:
                            answered.add(a.seat)
                            emit(a.seat, f"fold_to_cbet_{tag}", a.kind is ActionKind.FOLD)
        # aggression frequency, check-raise, bet sizing
        checked, facing, bet_seen = set(), False, False
        cr_counted = set()
        for a in acts:
            if a.kind in (ActionKind.BET, ActionKind.RAISE, ActionKind.CALL, ActionKind.FOLD):
                emit(a.seat, f"afq_{tag}", a.kind in AGGRESSIVE)
            if street is not Street.RIVER and facing and a.seat in checked and a.seat not in cr_counted:
                cr_counted.add(a.seat)
                emit(a.seat, f"check_raise_{tag}", a.kind is ActionKind.RAISE)
            if a.kind is ActionKind.CHECK and not bet_seen:
                checked.add(a.seat)
            if a.kind is ActionKind.BET:
                emit(a.seat, "big_bet", a.amount > 0.75 * pot)
            if a.kind in AGGRESSIVE:
                facing = bet_seen = True
            pot += a.amount
        last = _last_raiser(acts)
        if last is not None:
            aggressor = last
        elif street is Street.FLOP:
            aggressor = None  # nobody bet the flop: no turn c-bet
    if saw_flop:
        folded = {a.seat for a in hist.actions if a.kind is ActionKind.FOLD}
        remaining = [s for s in range(hist.n_players) if s not in folded]
        showdown = len(remaining) >= 2
        for seat in saw_flop:
            emit(seat, "wtsd", showdown and seat in remaining)
            if showdown and seat in remaining:
                emit(seat, "wsd", bool(hist.payoffs) and hist.payoffs[seat] > 0)

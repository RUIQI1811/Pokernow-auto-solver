"""Import PokerNow CSV logs (the table owner's own export) as public hand histories.

Only hands of plain No-Limit Hold'em with ordinary blinds are converted.
Bomb pots, double boards, run-it-twice, straddles, antes and missed-blind posts
change the betting structure the statistics assume, so those hands are skipped
and counted in the report. The exporter's own hole cards ("Your hand is ...")
are dropped unless they were shown: an imported history holds exactly what a
player at the table saw of everyone else.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from apai.core.types import ActionKind, ActionRecord, HandHistory, Street
from apai.data._livetracker import ActionType, Hand, parse_session
from apai.data._livetracker import Street as LTStreet

_STREET = {
    LTStreet.PREFLOP: Street.PREFLOP,
    LTStreet.FLOP: Street.FLOP,
    LTStreet.TURN: Street.TURN,
    LTStreet.RIVER: Street.RIVER,
}
_KIND = {
    ActionType.SMALL_BLIND: ActionKind.POST_SB,
    ActionType.BIG_BLIND: ActionKind.POST_BB,
    ActionType.FOLD: ActionKind.FOLD,
    ActionType.CHECK: ActionKind.CHECK,
    ActionType.CALL: ActionKind.CALL,
    ActionType.BET: ActionKind.BET,
    ActionType.RAISE: ActionKind.RAISE,
}
_UNSUPPORTED = {
    ActionType.STRADDLE: "straddle",
    ActionType.ANTE: "ante",
    ActionType.MISSED_SMALL_BLIND: "missed blind post",
    ActionType.MISSED_BIG_BLIND: "missed blind post",
    ActionType.BOMB_POT: "bomb pot",
}
_IGNORED = (ActionType.UNCALLED_RETURN, ActionType.COLLECT, ActionType.SHOW, ActionType.MUCK)


@dataclass
class ImportReport:
    hands: list[HandHistory] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)  # reason -> count


def load_pokernow_log(path: str | Path) -> ImportReport:
    path = Path(path)
    session = parse_session(path.read_text(encoding="utf-8"), source_name=path.name)
    report = ImportReport()
    for hand in session.hands:
        reason = _unsupported(hand)
        if reason:
            report.skipped[reason] += 1
            continue
        report.hands.append(_convert(hand, path.stem))
    return report


def _unsupported(hand: Hand) -> str | None:
    if "hold" not in (hand.game_type or "").lower() or "omaha" in (hand.game_type or "").lower():
        return f"game type {hand.game_type!r}"
    if hand.bomb_pot or hand.double_board or hand.run_it_twice or len(hand.board_runs) > 1:
        return "bomb pot / double board / run it twice"
    if hand.dealer is None:
        return "dead button"
    if hand.unparsed:
        return "unparsed lines"
    for a in hand.actions:
        if a.type in _UNSUPPORTED:
            return _UNSUPPORTED[a.type]
    if hand.small_blind is None or hand.big_blind is None:
        return "missing blinds"
    if hand.chip_mismatch:
        return "chip accounting mismatch"
    return None


def _convert(hand: Hand, table_id: str) -> HandHistory:
    seats = sorted(hand.seats, key=lambda s: s.seat)
    players = [s.player for s in seats]
    index = {p: i for i, p in enumerate(players)}
    actions: list[ActionRecord] = []
    street_total: Counter = Counter()
    street = Street.PREFLOP
    for a in hand.actions:
        if a.type in _IGNORED:
            continue
        st = _STREET[a.street]
        if st is not street:
            street, street_total = st, Counter()
        kind = _KIND[a.type]
        if st is Street.PREFLOP and kind is ActionKind.BET:
            kind = ActionKind.RAISE  # preflop the blinds are the bet
        amount = a.amount or 0
        street_total[a.player] += amount
        actions.append(
            ActionRecord(st, index[a.player], kind, amount, street_total[a.player], all_in=a.all_in)
        )
    shown = {index[p]: tuple(c) for p, c in hand.shown_cards.items() if len(c) == 2 and p in index}
    return HandHistory(
        hand_id=f"{table_id}#{hand.number}" if not hand.id else hand.id,
        table_id=table_id,
        deck_seed=None,
        players=players,
        button=index[hand.dealer],
        small_blind=hand.small_blind,
        big_blind=hand.big_blind,
        starting_stacks=[s.stack for s in seats],
        hole_cards=dict(shown),
        board=list(hand.board),
        actions=actions,
        shown=dict(shown),
        payoffs=[hand.net(p) for p in players],
    )

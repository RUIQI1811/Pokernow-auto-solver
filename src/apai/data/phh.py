"""Reader for heads-up no-limit hands in the PHH format (https://phh.readthedocs.io).

Used to measure how people play from the public HandHQ hands (July 2009, anonymized) in
"A Dataset of Poker Hand Histories" (doi:10.5281/zenodo.10796885, CC BY 4.0). Heads-up, PHH
lists the big blind first and the button second, so player ``p1`` becomes seat 0 (big blind)
and ``p2`` seat 1 (button). Amounts are stored in cents.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterable, Iterator

from apai.core.types import ActionKind, ActionRecord, HandHistory, Street

_FIELDS = ("antes", "blinds_or_straddles", "starting_stacks", "actions", "players")


def read_heads_up(lines: Iterable[str], part: int = 0, parts: int = 1) -> Iterator[HandHistory]:
    """Heads-up hands without antes from the lines of a ``.phhs`` file. Hands that do not
    state the stacks, or whose actions make no sense, are left out. ``part`` of ``parts`` reads
    every ``parts``-th hand of the file, so that several processes can share the work."""
    hand: dict[str, str] = {}
    seen = -1
    for line in lines:
        key, sep, value = line.partition(" = ")
        if key.startswith("["):  # "[12]" starts the next hand
            hand = {}
        elif sep and key in _FIELDS:
            hand[key] = value.strip()
            if key == "players" and len(hand) == len(_FIELDS):
                seen += 1
                if seen % parts != part:
                    continue
                hist = heads_up_hand(hand)
                if hist is not None:
                    yield hist


def heads_up_hand(fields: dict[str, str]) -> HandHistory | None:
    """One hand from the raw text of its fields, or None (see :func:`read_heads_up`)."""
    if fields["blinds_or_straddles"].count(",") != 1 or "inf" in fields["starting_stacks"]:
        return None
    small, big = (_cents(x) for x in ast.literal_eval(fields["blinds_or_straddles"]))
    if any(ast.literal_eval(fields["antes"])) or not 0 < small < big:
        return None
    start = [_cents(x) for x in ast.literal_eval(fields["starting_stacks"])]
    hist = HandHistory(
        hand_id="",
        table_id="phh",
        deck_seed=None,
        players=ast.literal_eval(fields["players"]),
        button=1,
        small_blind=small,
        big_blind=big,
        starting_stacks=start,
        hole_cards={},
        board=[],
    )
    street = 0
    bets = [min(big, start[0]), min(small, start[1])]
    stacks = [start[0] - bets[0], start[1] - bets[1]]
    for seat, kind in ((1, ActionKind.POST_SB), (0, ActionKind.POST_BB)):
        hist.actions.append(
            ActionRecord(Street.PREFLOP, seat, kind, bets[seat], bets[seat], stacks[seat] == 0)
        )
    for text in ast.literal_eval(fields["actions"]):
        words = text.split()
        if words[0] == "d":
            if words[1] == "db":
                hist.board += [words[2][i : i + 2] for i in range(0, len(words[2]), 2)]
                street, bets = max(len(hist.board) - 2, 0), [0, 0]
            continue
        seat, act = int(words[0][1:]) - 1, words[1]
        if act == "sm":
            if len(words) > 2 and "?" not in words[2]:
                hist.shown[seat] = (words[2][:2], words[2][2:4])
            continue
        top = max(bets)
        if act == "f":
            kind, to = ActionKind.FOLD, bets[seat]
        elif act == "cc":
            to = min(top, bets[seat] + stacks[seat])
            kind = ActionKind.CALL if to > bets[seat] else ActionKind.CHECK
        elif act == "cbr":
            to = _cents(float(words[2]))
            kind = ActionKind.RAISE if top else ActionKind.BET
            if to <= top:
                return None
        else:
            return None
        delta = to - bets[seat]
        if delta > stacks[seat]:
            return None
        bets[seat] = to
        stacks[seat] -= delta
        hist.actions.append(
            ActionRecord(Street.from_index(street), seat, kind, delta, to, delta > 0 and stacks[seat] == 0)
        )
    hist.hole_cards = dict(hist.shown)
    return hist


def _cents(x: float) -> int:
    return math.floor(x * 100 + 0.5)

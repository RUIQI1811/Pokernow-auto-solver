"""Reader for no-limit hold'em hands in the PHH format (https://phh.readthedocs.io).

Used to measure how people play from the public HandHQ hands (July 2009, anonymized) in
"A Dataset of Poker Hand Histories" (doi:10.5281/zenodo.10796885, CC BY 4.0). Player ``p1`` becomes
seat 0 and so on: PHH starts with the small blind and ends with the button, but heads-up it lists the
big blind first and the button second. Amounts are stored in cents.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterable, Iterator

from apai.core.types import ActionKind, ActionRecord, HandHistory, Street

_FIELDS = ("antes", "blinds_or_straddles", "starting_stacks", "actions", "players")


def read_hands(
    lines: Iterable[str], n_players: int = 2, part: int = 0, parts: int = 1
) -> Iterator[HandHistory]:
    """Hands dealt to ``n_players``, without antes or extra blinds, from the lines of a ``.phhs`` file.
    Hands that do not state the stacks, or whose actions make no sense, are left out. ``part`` of ``parts`` reads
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
                hist = parse_hand(hand, n_players)
                if hist is not None:
                    yield hist


def parse_hand(fields: dict[str, str], n_players: int = 2) -> HandHistory | None:
    """One hand from the raw text of its fields, or None (see :func:`read_hands`)."""
    if fields["blinds_or_straddles"].count(",") != n_players - 1 or "inf" in fields["starting_stacks"]:
        return None
    small, big, *extra = (_cents(x) for x in ast.literal_eval(fields["blinds_or_straddles"]))
    if any(ast.literal_eval(fields["antes"])) or any(extra) or not 0 < small < big:
        return None
    start = [_cents(x) for x in ast.literal_eval(fields["starting_stacks"])]
    hist = HandHistory(
        hand_id="",
        table_id="phh",
        deck_seed=None,
        players=ast.literal_eval(fields["players"]),
        button=n_players - 1,
        small_blind=small,
        big_blind=big,
        starting_stacks=start,
        hole_cards={},
        board=[],
    )
    street = 0
    sb, bb = (1, 0) if n_players == 2 else (0, 1)
    bets = [0] * n_players
    bets[sb], bets[bb] = min(small, start[sb]), min(big, start[bb])
    stacks = [x - b for x, b in zip(start, bets, strict=True)]
    for seat, kind in ((sb, ActionKind.POST_SB), (bb, ActionKind.POST_BB)):
        hist.actions.append(
            ActionRecord(Street.PREFLOP, seat, kind, bets[seat], bets[seat], stacks[seat] == 0)
        )
    for text in ast.literal_eval(fields["actions"]):
        words = text.split()
        if words[0] == "d":
            if words[1] == "db":
                hist.board += [words[2][i : i + 2] for i in range(0, len(words[2]), 2)]
                street, bets = max(len(hist.board) - 2, 0), [0] * n_players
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

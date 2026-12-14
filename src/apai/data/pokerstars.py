"""Write PokerNow hands as PokerStars-format hand histories.

Hand2Note (and PokerTracker 4) do not read PokerNow logs, but they import
PokerStars text histories from a watched folder. Each converted hand is a
plain PokerStars cash hand: chips are written as dollars (a 1/2 PokerNow table
shows as $1/$2), seats are renumbered 1..n in table order, and the table size
is the smallest of 2/6/9/10 that holds the log's biggest hand.

Hands whose structure PokerStars text cannot express the same way
(bomb pots, run it twice, straddles, antes, missed-blind posts, dead buttons)
are skipped and counted, as in :mod:`apai.data.pokernow`. A hand still in
progress when the log was downloaded is left out, so it is written on a later
download once it has ended.

The exporter's own hole cards ("Your hand is ...") are written as the hero's
``Dealt to`` line. Other players' cards appear only if they were shown.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import combinations
from pathlib import Path

from apai.data._livetracker import ActionType, Hand, Session, parse_session
from apai.data._livetracker import Street as LTStreet

_SKIP = {
    ActionType.STRADDLE: "straddle",
    ActionType.ANTE: "ante",
    ActionType.MISSED_SMALL_BLIND: "missed blind post",
    ActionType.MISSED_BIG_BLIND: "missed blind post",
    ActionType.BOMB_POT: "bomb pot",
}
_STREET_NAME = {LTStreet.FLOP: "Flop", LTStreet.TURN: "Turn", LTStreet.RIVER: "River"}
_NEXT = {LTStreet.PREFLOP: LTStreet.FLOP, LTStreet.FLOP: LTStreet.TURN, LTStreet.TURN: LTStreet.RIVER}
_BOARD_LEN = {LTStreet.FLOP: 3, LTStreet.TURN: 4, LTStreet.RIVER: 5}
_HAND_NO = re.compile(r"^PokerStars Hand #(\d+):", re.M)


@dataclass
class ConvertReport:
    hands: list[str] = field(default_factory=list)  # PokerStars text, one per hand
    numbers: list[int] = field(default_factory=list)  # PokerStars hand number per hand
    skipped: Counter = field(default_factory=Counter)  # reason -> count
    hero: str | None = None


def game_id_of(path: str | Path) -> str:
    """PokerNow names its export ``poker_now_log_<game id>.csv``."""
    stem = Path(path).stem
    return stem.removeprefix("poker_now_log_") or stem


def convert_session(session: Session, game_id: str, hero: str | None = None) -> ConvertReport:
    """Convert every finished, plain hold'em hand of a parsed log.

    ``hero`` is a PokerNow name (``"rich"``) or full key (``"rich @ abc"``); when
    omitted the parser's best guess is used (the player whose shown cards matched
    the exporter's own cards).
    """
    report = ConvertReport()
    hero_key = _resolve_hero(session, hero)
    report.hero = hero_key
    names = _names(session)
    hands = [h for h in session.hands if h.ended_at is not None]
    report.skipped["unfinished (written on a later download)"] = len(session.hands) - len(hands)
    if not report.skipped["unfinished (written on a later download)"]:
        del report.skipped["unfinished (written on a later download)"]
    max_seats = _table_size(max((len(h.seats) for h in hands), default=2))
    for hand in hands:
        reason = _unsupported(hand)
        if reason:
            report.skipped[reason] += 1
            continue
        number = hand_number(game_id, hand)
        report.hands.append(_write_hand(hand, number, game_id, names, max_seats, hero_key))
        report.numbers.append(number)
    return report


def convert_log(path: str | Path, hero: str | None = None) -> ConvertReport:
    path = Path(path)
    session = parse_session(path.read_text(encoding="utf-8-sig"), source_name=path.name)
    return convert_session(session, game_id_of(path), hero)


def append_new_hands(report: ConvertReport, out_file: str | Path) -> int:
    """Append the hands not already in ``out_file``; return how many were written.

    Only appending keeps a tracker's auto-import from reading a hand twice when
    the same game's log is downloaded again later.
    """
    out_file = Path(out_file)
    have: set[int] = set()
    if out_file.exists():
        have = {int(n) for n in _HAND_NO.findall(out_file.read_text(encoding="utf-8-sig"))}
    new = [t for t, n in zip(report.hands, report.numbers, strict=True) if n not in have]
    if new:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("a", encoding="utf-8", newline="\n") as f:
            for text in new:
                f.write(text + "\n\n\n")
    return len(new)


def hand_number(game_id: str, hand: Hand) -> int:
    """A stable 12-digit PokerStars hand number for a PokerNow hand."""
    key = f"{game_id}/{hand.id or hand.number}".encode()
    return 100_000_000_000 + int(hashlib.sha1(key).hexdigest(), 16) % 900_000_000_000


# --------------------------------------------------------------------------- helpers


def _unsupported(hand: Hand) -> str | None:
    game = (hand.game_type or "").lower()
    if "hold" not in game or "no limit" not in game:
        return f"game type {hand.game_type!r}"
    if hand.bomb_pot or hand.double_board or hand.run_it_twice or len(hand.board_runs) > 1:
        return "bomb pot / double board / run it twice"
    if hand.dealer is None or hand.dealer not in hand.players:
        return "dead button"
    if hand.unparsed:
        return "unparsed lines"
    for a in hand.actions:
        if a.type in _SKIP:
            return _SKIP[a.type]
    if hand.small_blind is None or hand.big_blind is None:
        return "missing blinds"
    if hand.chip_mismatch:
        return "chip accounting mismatch"
    return None


def _resolve_hero(session: Session, hero: str | None) -> str | None:
    if not hero:
        return session.hero
    players = session.players
    if hero in players:
        return hero
    matches = [p for p in players if p.split(" @ ")[0] == hero]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"hero {hero!r} matches {len(matches)} players in this log; use the full 'name @ id' key"
        if matches
        else f"hero {hero!r} is not a player in this log"
    )


def _names(session: Session) -> dict[str, str]:
    """PokerStars name per player key: the PokerNow name, made unique and safe."""
    out: dict[str, str] = {}
    used: Counter = Counter()
    for key in session.players:
        base = re.sub(r"[:\[\]()]", "", key.split(" @ ")[0]).strip() or "player"
        used[base] += 1
        out[key] = base if used[base] == 1 else f"{base}_{used[base]}"
    return out


def _table_size(n: int) -> int:
    return next(s for s in (2, 6, 9, 10) if s >= n) if n <= 10 else n


def _money(x: int | float) -> str:
    x = round(x, 2)
    return f"${int(x)}" if float(x).is_integer() else f"${x:.2f}"


def _cards(cards: list[str] | tuple[str, ...]) -> str:
    return "[" + " ".join(cards) + "]"


def _eastern(dt: datetime) -> datetime:
    """UTC -> US Eastern time (the zone PokerStars stamps), without tz data files."""
    dt = dt.astimezone(UTC).replace(tzinfo=None)
    y = dt.year

    def nth_sunday(month: int, n: int) -> datetime:
        d = datetime(y, month, 1)
        d += timedelta(days=(6 - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)

    dst_start = nth_sunday(3, 2) + timedelta(hours=7)  # 2:00 EST = 07:00 UTC
    dst_end = nth_sunday(11, 1) + timedelta(hours=6)  # 2:00 EDT = 06:00 UTC
    return dt - timedelta(hours=4 if dst_start <= dt < dst_end else 5)


def _write_hand(
    hand: Hand,
    number: int,
    game_id: str,
    names: dict[str, str],
    max_seats: int,
    hero: str | None,
) -> str:
    seats = sorted(hand.seats, key=lambda s: s.seat)
    seat_no = {s.player: i + 1 for i, s in enumerate(seats)}
    nm = names.get
    sb, bb = hand.small_blind, hand.big_blind
    when = hand.started_at or hand.ended_at
    stamp = _eastern(when).strftime("%Y/%m/%d %H:%M:%S") + " ET" if when else "1970/01/01 00:00:00 ET"
    table = f"PokerNow {game_id[:12]}"
    lines = [
        f"PokerStars Hand #{number}:  Hold'em No Limit ({_money(sb)}/{_money(bb)} USD) - {stamp}",
        f"Table '{table}' {max_seats}-max Seat #{seat_no[hand.dealer]} is the button",
    ]
    for s in seats:
        lines.append(f"Seat {seat_no[s.player]}: {nm(s.player)} ({_money(s.stack)} in chips)")

    street = LTStreet.PREFLOP
    put: Counter = Counter()  # chips in front of each player on this street
    top = 0  # highest bet on this street
    folded_on: dict[str, str] = {}
    board = hand.board
    shows: list = []
    mucks: list[str] = []
    collects: list = []
    blinds_done = False

    def open_street(st: LTStreet) -> None:
        nonlocal street, put, top
        street, put, top = st, Counter(), 0
        if st is LTStreet.FLOP:
            lines.append(f"*** FLOP *** {_cards(board[:3])}")
        elif st is LTStreet.TURN:
            lines.append(f"*** TURN *** {_cards(board[:3])} {_cards(board[3:4])}")
        elif st is LTStreet.RIVER:
            lines.append(f"*** RIVER *** {_cards(board[:4])} {_cards(board[4:5])}")

    def hole_cards() -> None:
        nonlocal blinds_done
        if blinds_done:
            return
        blinds_done = True
        lines.append("*** HOLE CARDS ***")
        if hero and hero in seat_no and len(hand.hero_cards) == 2:
            lines.append(f"Dealt to {nm(hero)} {_cards(hand.hero_cards)}")

    for a in hand.actions:
        who = nm(a.player)
        t = a.type
        if t in (ActionType.SMALL_BLIND, ActionType.BIG_BLIND):
            amt = a.amount or 0
            put[a.player] += amt
            top = max(top, put[a.player])
            label = "small" if t is ActionType.SMALL_BLIND else "big"
            allin = " and is all-in" if a.all_in else ""
            lines.append(f"{who}: posts {label} blind {_money(amt)}{allin}")
            continue
        if t is ActionType.SHOW:
            shows.append(a)
            continue
        if t is ActionType.MUCK:
            mucks.append(a.player)
            continue
        if t is ActionType.COLLECT:
            collects.append(a)
            continue
        hole_cards()
        if t is ActionType.UNCALLED_RETURN:
            if not a.amount:
                continue
            put[a.player] -= a.amount
            lines.append(f"Uncalled bet ({_money(a.amount or 0)}) returned to {who}")
            continue
        while a.street in _STREET_NAME and _order(street) < _order(a.street):
            open_street(_NEXT[street])
        allin = " and is all-in" if a.all_in else ""
        if t is ActionType.FOLD:
            folded_on.setdefault(
                a.player, "before Flop" if street is LTStreet.PREFLOP else f"on the {_STREET_NAME[street]}"
            )
            lines.append(f"{who}: folds")
        elif t is ActionType.CHECK:
            lines.append(f"{who}: checks")
        elif t is ActionType.CALL:
            amt = a.amount or 0
            put[a.player] += amt
            lines.append(f"{who}: calls {_money(amt)}{allin}")
        elif t in (ActionType.BET, ActionType.RAISE):
            amt = a.amount or 0
            to = put[a.player] + amt
            if top == 0:
                lines.append(f"{who}: bets {_money(amt)}{allin}")
            else:
                lines.append(f"{who}: raises {_money(to - top)} to {_money(to)}{allin}")
            put[a.player] = to
            top = max(top, to)

    hole_cards()  # a hand that ended during the blinds still gets its header
    # streets dealt after everyone was all-in carry no actions
    while street is not LTStreet.RIVER and len(board) >= _BOARD_LEN[_NEXT[street]]:
        open_street(_NEXT[street])

    survivors = [p for p in hand.players if p not in folded_on]
    showdown = len(survivors) >= 2
    shown: dict[str, list[str]] = {}
    for a in shows:
        if len(a.cards) == 2:
            shown[a.player] = list(a.cards)
    if showdown:
        lines.append("*** SHOW DOWN ***")
    for p, cards in shown.items():
        lines.append(f"{nm(p)}: shows {_cards(cards)} ({describe_hand(cards + list(board))})")
    for p in mucks:
        if p not in shown:
            lines.append(f"{nm(p)}: mucks hand")
    won: Counter = Counter()
    for a in collects:
        won[a.player] += a.amount or 0
    for p, amt in won.items():
        lines.append(f"{nm(p)} collected {_money(amt)} from pot")

    lines.append("*** SUMMARY ***")
    lines.append(f"Total pot {_money(hand.pot)} | Rake {_money(hand.rake)}")
    if board:
        lines.append(f"Board {_cards(board)}")
    for s in seats:
        p = s.player
        tag = ""
        if p == hand.dealer:
            tag += " (button)"
        if any(x.player == p and x.type is ActionType.SMALL_BLIND for x in hand.actions):
            tag += " (small blind)"
        if any(x.player == p and x.type is ActionType.BIG_BLIND for x in hand.actions):
            tag += " (big blind)"
        head = f"Seat {seat_no[p]}: {nm(p)}{tag}"
        if p in folded_on:
            lines.append(f"{head} folded {folded_on[p]}")
        elif p in shown and won[p]:
            lines.append(f"{head} showed {_cards(shown[p])} and won ({_money(won[p])})")
        elif p in shown:
            lines.append(f"{head} showed {_cards(shown[p])} and lost")
        elif won[p]:
            lines.append(f"{head} collected ({_money(won[p])})")
        elif p in mucks:
            lines.append(f"{head} mucked")
        else:
            lines.append(f"{head} lost")
    return "\n".join(lines)


_RANKS = "23456789TJQKA"
_ONE = [
    "Deuce",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Jack",
    "Queen",
    "King",
    "Ace",
]
_MANY = [
    "Deuces",
    "Threes",
    "Fours",
    "Fives",
    "Sixes",
    "Sevens",
    "Eights",
    "Nines",
    "Tens",
    "Jacks",
    "Queens",
    "Kings",
    "Aces",
]


def _score(cards: tuple[str, ...]) -> tuple:
    """(category, tiebreak ranks...) of up to five cards; category 0 = high card .. 8 = straight flush."""
    ranks = sorted((_RANKS.index(c[0]) for c in cards), reverse=True)
    counts = Counter(ranks)
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    flush = len(cards) == 5 and len({c[1] for c in cards}) == 1
    high = None
    if len(cards) == 5 and len(counts) == 5:
        if ranks[0] - ranks[4] == 4:
            high = ranks[0]
        elif ranks == [12, 3, 2, 1, 0]:
            high = 3  # wheel: Ace to Five
    shape = [n for _, n in groups]
    if high is not None and flush:
        return (8, high)
    if shape[0] == 4:
        return (7, *(r for r, _ in groups))
    if shape[:2] == [3, 2]:
        return (6, *(r for r, _ in groups))
    if flush:
        return (5, *ranks)
    if high is not None:
        return (4, high)
    if shape[0] == 3:
        return (3, *(r for r, _ in groups))
    if shape[:2] == [2, 2]:
        return (2, *(r for r, _ in groups))
    if shape[0] == 2:
        return (1, *(r for r, _ in groups))
    return (0, *ranks)


def describe_hand(cards: list[str]) -> str:
    """PokerStars' showdown wording for the best five of ``cards``, e.g. "a pair of Kings"."""
    best = max(_score(c) for c in combinations(cards, min(5, len(cards))))
    cat, top = best[0], best[1]
    if cat == 8:
        return (
            "a Royal Flush"
            if top == 12
            else f"a straight flush, {_ONE[top - 4] if top != 3 else 'Ace'} to {_ONE[top]}"
        )
    if cat == 7:
        return f"four of a kind, {_MANY[top]}"
    if cat == 6:
        return f"a full house, {_MANY[top]} full of {_MANY[best[2]]}"
    if cat == 5:
        return f"a flush, {_ONE[top]} high"
    if cat == 4:
        return f"a straight, {_ONE[top - 4] if top != 3 else 'Ace'} to {_ONE[top]}"
    if cat == 3:
        return f"three of a kind, {_MANY[top]}"
    if cat == 2:
        return f"two pair, {_MANY[top]} and {_MANY[best[2]]}"
    if cat == 1:
        return f"a pair of {_MANY[top]}"
    return f"high card {_ONE[top]}"


def _order(st: LTStreet) -> int:
    return [LTStreet.PREFLOP, LTStreet.FLOP, LTStreet.TURN, LTStreet.RIVER, LTStreet.SHOWDOWN].index(st)

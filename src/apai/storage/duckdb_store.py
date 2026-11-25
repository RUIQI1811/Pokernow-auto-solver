"""Hand-history storage in DuckDB.

Three tables: ``hands`` (one row per hand), ``seats`` (one row per player
per hand) and ``actions`` (one row per public action, in order).

``seats.hole_cards`` holds the simulator's ground truth and must not be read
by opponent-modeling code; ``seats.shown_cards`` is what a tracker at a
real table would see. ``store_hidden=False`` leaves the hidden column empty,
which is how histories from a real table are stored.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import duckdb

from apai.core.types import HandHistory

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hands (
    hand_id VARCHAR PRIMARY KEY,
    table_id VARCHAR,
    hand_no BIGINT,
    deck_seed BIGINT,
    n_players INTEGER,
    button INTEGER,
    small_blind INTEGER,
    big_blind INTEGER,
    board VARCHAR
);
CREATE TABLE IF NOT EXISTS seats (
    hand_id VARCHAR,
    seat INTEGER,
    player VARCHAR,
    starting_stack INTEGER,
    hole_cards VARCHAR,
    shown_cards VARCHAR,
    payoff INTEGER
);
CREATE TABLE IF NOT EXISTS actions (
    hand_id VARCHAR,
    seq INTEGER,
    street VARCHAR,
    seat INTEGER,
    player VARCHAR,
    kind VARCHAR,
    amount INTEGER,
    to_amount INTEGER,
    all_in BOOLEAN
);
"""


class HandStore:
    def __init__(self, path: str | Path = ":memory:", store_hidden: bool = True) -> None:
        self.con = duckdb.connect(str(path))
        self.con.execute(_SCHEMA)
        self.store_hidden = store_hidden
        self._next_no = (self.con.execute("SELECT coalesce(max(hand_no), 0) FROM hands").fetchone()[0]) + 1

    def add(self, histories: Iterable[HandHistory]) -> int:
        hands, seats, actions = [], [], []
        for h in histories:
            hands.append(
                (
                    h.hand_id,
                    h.table_id,
                    self._next_no,
                    h.deck_seed,
                    h.n_players,
                    h.button,
                    h.small_blind,
                    h.big_blind,
                    " ".join(h.board),
                )
            )
            self._next_no += 1
            for s in range(h.n_players):
                hole = " ".join(h.hole_cards.get(s, ())) if self.store_hidden else None
                shown = " ".join(h.shown[s]) if s in h.shown else None
                seats.append((h.hand_id, s, h.players[s], h.starting_stacks[s], hole, shown, h.payoffs[s]))
            for i, a in enumerate(h.actions):
                actions.append(
                    (
                        h.hand_id,
                        i,
                        a.street.value,
                        a.seat,
                        h.players[a.seat],
                        a.kind.value,
                        a.amount,
                        a.to_amount,
                        a.all_in,
                    )
                )
        if not hands:
            return 0
        self.con.executemany("INSERT INTO hands VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", hands)
        self.con.executemany("INSERT INTO seats VALUES (?, ?, ?, ?, ?, ?, ?)", seats)
        self.con.executemany("INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", actions)
        return len(hands)

    def query(self, sql: str, params: list | None = None):
        return self.con.execute(sql, params or []).fetchall()

    def close(self) -> None:
        self.con.close()

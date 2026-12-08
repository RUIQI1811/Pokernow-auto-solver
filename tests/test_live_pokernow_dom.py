"""Replays readings recorded on a real PokerNow table (a private test table,
2026-12-02, heads-up 1/2, both seats played by hand)."""

import json
from pathlib import Path

from apai.core.types import Action, ActionKind
from apai.live.pokernow_dom import parse_card, parse_raw
from apai.live.session import LiveSession
from apai.live.tracker import HandTracker

RAW = [
    json.loads(x["s"])
    for x in json.loads(
        (Path(__file__).parent / "fixtures" / "pokernow_dom_snaps.json").read_text(encoding="utf-8")
    )
]

P, C, CH, B, R, F = (
    ActionKind.POST_SB,
    ActionKind.CALL,
    ActionKind.CHECK,
    ActionKind.BET,
    ActionKind.RAISE,
    ActionKind.FOLD,
)
EXPECTED = {
    ("6h", "Ts"): [
        ("villain", P, 1),
        ("apai-bot", ActionKind.POST_BB, 2),
        ("villain", C, 2),
        ("apai-bot", CH, 2),
        ("apai-bot", CH, 0),
        ("villain", CH, 0),
        ("apai-bot", CH, 0),
        ("villain", CH, 0),
        ("apai-bot", B, 4),
        ("villain", F, 0),
    ],
    ("9d", "9h"): [
        ("villain", P, 1),
        ("apai-bot", ActionKind.POST_BB, 2),
        ("villain", C, 2),
        ("apai-bot", R, 20),
        ("villain", C, 20),
        ("apai-bot", CH, 0),
        ("villain", B, 218),
        ("apai-bot", F, 0),
    ],
    ("2h", "6d"): [
        ("villain", P, 1),
        ("apai-bot", ActionKind.POST_BB, 2),
        ("villain", R, 6),
        ("apai-bot", C, 6),
        ("apai-bot", B, 9),
        ("villain", C, 9),
        ("apai-bot", B, 133),
        ("villain", C, 133),
    ],
}


def replay():
    t = HandTracker()
    hands = {}
    for raw in RAW:
        snap = parse_raw(raw)
        if snap is None:
            continue
        t.update(snap)
        h = t.hand
        if h is not None:
            hands[h.hole_cards] = [(h.names[a.seat], a.kind, a.to_amount) for a in h.actions]
    return hands


def test_cards():
    assert parse_card("card-container card-h  card-s-T flipped card-p2   med  sub-suit |10hh") == "Th"
    assert parse_card("card-container     card-p1 med  sub-suit ") is None


def test_only_own_cards_are_read():
    snaps = [s for s in map(parse_raw, RAW) if s]
    assert {s.hole_cards for s in snaps} >= {("9d", "9h"), ("2h", "6d")}
    # villain showed As Js at showdown; nothing about them may reach a snapshot
    assert not any("As" in s.hole_cards for s in snaps)


def test_recorded_hands_replay_exactly():
    hands = replay()
    assert len(hands) == 5
    for hole, want in EXPECTED.items():
        assert hands[hole] == want, hole


class Checker:
    def __init__(self):
        self.seen = []

    def act(self, obs):
        self.seen.append(obs)
        return Action.check() if obs.legal.can_check else Action.call()


class Source:
    def __init__(self):
        self.i = 0

    def read(self):
        while self.i < len(RAW):
            s = parse_raw(RAW[self.i])
            self.i += 1
            if s:
                return s
        return None


def test_suggest_session_on_recording():
    agent = Checker()
    src = Source()
    sess = LiveSession(src, None, agent, mode="suggest", stable_reads=1)
    for _ in range(len(RAW)):
        sess.step()
    assert all(o.players[o.seat].name == "apai-bot" for o in agent.seen)
    first = agent.seen[0]  # hand 1, BB facing a limp
    assert first.legal.can_check and first.legal.min_raise_to == 4 and first.pot == 4
    sb = next(o for o in agent.seen if o.hole_cards == ("Qd", "7c"))  # SB to act
    assert sb.legal.call_amount == 1 and sb.legal.max_raise_to == 160

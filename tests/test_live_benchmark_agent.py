import json
from types import SimpleNamespace

import pytest

from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, HandHistory, Street
from apai.live.benchmark_agent import BenchmarkAgent
from apai.solvers.preflop import LazyPreflop

P, F = Street.PREFLOP, Street.FLOP


def _hand(i):
    # HU: a (button) raises, b calls; flop b checks, a bets, b folds
    acts = [
        (P, 0, K.POST_SB, 1),
        (P, 1, K.POST_BB, 2),
        (P, 0, K.RAISE, 6),
        (P, 1, K.CALL, 6),
        (F, 1, K.CHECK, 0),
        (F, 0, K.BET, 4),
        (F, 1, K.FOLD, 0),
    ]
    return HandHistory(
        hand_id=f"h{i}",
        table_id="t",
        deck_seed=None,
        players=["a", "b"],
        button=0,
        small_blind=1,
        big_blind=2,
        starting_stacks=[200, 200],
        hole_cards={},
        board=[],
        actions=[ActionRecord(st, seat, kind, amt, 0) for st, seat, kind, amt in acts],
        shown={},
    )


def _agent(path, **kw):
    a = BenchmarkAgent(client=None, refresh=4, reads_file=path, **kw)
    a.opponent = "b"  # as if act() had seen b across the table
    return a


def test_reads_are_saved_and_picked_up_after_a_restart(tmp_path):
    path = tmp_path / "reads.json"
    a = _agent(path)
    for i in range(5):
        a.observe(_hand(i))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["b"]["hands"] == 5 and saved["b"]["version"] == 1

    b = _agent(path)
    t = b.tracker("b")
    assert (t.hands, t.version) == (5, 1)
    assert t.summary() == a.tracker("b").summary()
    b.observe(_hand(5))
    assert json.loads(path.read_text(encoding="utf-8"))["b"]["hands"] == 6


def test_other_opponents_and_unknown_names_are_kept_apart(tmp_path):
    path = tmp_path / "reads.json"
    path.write_text(
        json.dumps({"zed": {"hands": 7, "version": 0, "pending": {}, "cells": {}}}), encoding="utf-8"
    )
    a = _agent(path)
    a.observe(_hand(0))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["zed"]["hands"] == 7 and saved["b"]["hands"] == 1
    a.opponent = "nobody-here"
    a.observe(_hand(1))  # b's hand, but the current opponent is not in it
    assert json.loads(path.read_text(encoding="utf-8"))["b"]["hands"] == 1


def test_bad_reads_file_starts_fresh(tmp_path):
    path = tmp_path / "reads.json"
    path.write_text("{not json", encoding="utf-8")
    a = _agent(path)
    assert a.tracker("b").hands == 0


def test_status_line(tmp_path):
    a = _agent(None, first_read=2)
    assert "2 手后开始针对" in a.status()
    for i in range(2):
        a.observe(_hand(i))
    assert "按 2 手的判断" in a.status() and "力度 30%" in a.status()
    ramped = _agent(None, first_read=2, trust_ramp=4)
    for i in range(2):
        ramped.observe(_hand(i))
    assert "力度 15%" in ramped.status()


def _watch(agent, hands):
    agent.current = agent._trained_agent("b")  # as if act() had just used it
    for i in range(hands):
        hand = _hand(i)
        hand.board = ["As", "7d", "2c"]
        agent.observe(hand)


def test_trained_read_is_saved_with_the_hands_still_waiting(tmp_path):
    path = tmp_path / "reads.json"
    a = _agent(path, trained_read=0.75)
    assert _watch(a, 0) is None
    _watch(a, 7)  # fewer than one update
    b = _agent(path, trained_read=0.75)
    assert b.trained("b").hands == 7 and abs(b.trained("b").z).max() > 0
    assert b.tracker("b").hands == 7  # the counted read goes on in the background
    _watch(b, 18)
    assert b.trained("b").version == 1 and "按他的牌针对" in b.status()

    c = _agent(path)  # switched off: nothing of it is used, and nothing is lost
    c.observe(_hand(0))
    saved = json.loads(path.read_text(encoding="utf-8"))["b"]
    assert not c.trained_reads and saved["hands"] == 26 and saved["trained"]["hands"] == 25


def test_a_new_opponent_gets_plain_gto_until_his_own_hands_are_read(tmp_path):
    path = tmp_path / "reads.json"
    a = _agent(path, trained_read=0.75, trained_ramp=100)
    _watch(a, 24)
    assert a.trained_agent.trust == 0 and "先按 GTO 打" in a.status()
    _watch(a, 1)
    assert a.trained_agent.trust == pytest.approx(0.75 / 4) and "力度 19%" in a.status()
    b = _agent(path, trained_read=0.75, trained_ramp=100)
    _watch(b, 0)
    assert b.trained_agent.trust == a.trained_agent.trust


def test_a_hand_the_trained_read_cannot_take_is_skipped(tmp_path):
    a = _agent(tmp_path / "reads.json", trained_read=0.75)
    _watch(a, 1)
    a.observe(_hand(1))  # the board was not read
    _watch(a, 1)
    assert a.tracker("b").hands == 3 and a.trained("b").hands == 2


@pytest.mark.parametrize(
    ("trust", "bb", "agent"),
    [
        (0.75, 100, "trained"),
        (0.75, 400, "trained"),
        (0.75, 450, "counted"),
        (0.75, 30, "counted"),
        (None, 100, "counted"),
    ],
)
def test_trained_read_plays_heads_up_at_the_stacks_it_knows(monkeypatch, trust, bb, agent):
    class Fake:
        def __init__(self, kind):
            self.kind = kind

        def act(self, obs):
            return self.kind

    monkeypatch.setattr("apai.live.benchmark_agent.OffsetGtoAgent", lambda *a, **k: Fake("counted"))
    monkeypatch.setattr("apai.live.benchmark_agent.TrainedGtoAgent", lambda *a, **k: Fake("trained"))
    me, him = (SimpleNamespace(name=n, stack=bb * 2 - paid) for n, paid in (("me", 1), ("him", 2)))
    blinds = [ActionRecord(P, 0, K.POST_SB, 1, 1), ActionRecord(P, 1, K.POST_BB, 2, 2)]
    a = BenchmarkAgent(client=None, trained_read=trust)
    obs = SimpleNamespace(me=me, players=[me, him], seat=0, big_blind=2, actions=blinds)
    assert a.act(obs) == agent and a.opponent == "him"


def _ring_hand(i):
    # 3-handed: me (button) folds, c raises from the SB, b calls in the BB; b folds to a flop bet
    acts = [
        (P, 1, K.POST_SB, 1),
        (P, 2, K.POST_BB, 2),
        (P, 0, K.FOLD, 0),
        (P, 1, K.RAISE, 6),
        (P, 2, K.CALL, 6),
        (F, 1, K.BET, 6),
        (F, 2, K.FOLD, 0),
    ]
    return HandHistory(
        hand_id=f"r{i}",
        table_id="t",
        deck_seed=None,
        players=["me", "c", "b"],
        button=0,
        small_blind=1,
        big_blind=2,
        starting_stacks=[200, 200, 200],
        hole_cards={},
        board=[],
        actions=[ActionRecord(st, seat, kind, amt, 0) for st, seat, kind, amt in acts],
        shown={},
    )


def test_ring_table_reads_every_opponent_but_not_ourselves(tmp_path):
    path = tmp_path / "reads.json"
    a = BenchmarkAgent(client=None, refresh=4, reads_file=path)
    a.observe(_ring_hand(0))  # our name not known yet: nothing counted
    assert a.trackers == {}
    a.me, a.players = "me", 3
    for i in range(4):
        a.observe(_ring_hand(i))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"b", "c"} and saved["b"]["hands"] == 4 and saved["c"]["version"] == 1
    assert a.status() == "3 人桌：2 位对手已有读数"


@pytest.mark.parametrize("search", [False, True])
def test_multiway_search_reaches_the_ring_agent(monkeypatch, search):
    game = SimpleNamespace(positions=["BTN", "SB", "BB"])
    monkeypatch.setattr(LazyPreflop, "load", lambda client, name: SimpleNamespace(game=game))
    a = BenchmarkAgent(client=None, ring_saves="ring{n}-100bb", multiway_search=search)
    assert a._ring(3).multiway_search is search


def test_ring_table_without_saves_gives_no_suggestion(tmp_path):
    a = BenchmarkAgent(client=None, refresh=4)
    with pytest.raises(ValueError):
        a._ring(6)

    class Broken:
        def preflop_load(self, name):
            raise RuntimeError("no such save")

    b = BenchmarkAgent(client=Broken(), refresh=4, ring_saves="ring{n}-100bb")
    with pytest.raises(ValueError):
        b._ring(4)
    assert b.ring_agents == {4: None}


@pytest.mark.parametrize("guard", [None, 0.9])
def test_river_jam_guard_reaches_the_heads_up_agent(monkeypatch, guard):
    seen = {}

    class Agent:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)

        def act(self, obs):
            return "acted"

    monkeypatch.setattr("apai.live.benchmark_agent.OffsetGtoAgent", Agent)
    me, him = SimpleNamespace(name="me"), SimpleNamespace(name="him")
    a = BenchmarkAgent(client=None, river_jam_guard=guard)
    assert a.act(SimpleNamespace(me=me, players=[me, him], seat=0)) == "acted"
    assert seen["river_jam_guard"] == guard

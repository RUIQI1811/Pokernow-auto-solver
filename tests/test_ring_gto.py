import os
import random

import pytest

from apai.agents import make_agent
from apai.agents.hand_strength import class_combos, equity, multi_range_equity
from apai.agents.ring_gto import RingGtoAgent, position_of
from apai.core.types import ActionKind, ActionRecord, LegalActions, Observation, PlayerView, Street
from apai.env import TableConfig
from apai.eval import run_match
from apai.solvers.gtopen import GTOpenClient, PreflopGame, ring_positions
from apai.solvers.preflop import LazyPreflop


class _NoTree(LazyPreflop):
    """A preflop game that has no nodes: every hand goes to the rule fallback."""

    def __init__(self, n=6):
        super().__init__(GTOpenClient("http://127.0.0.1:9"), PreflopGame.ring(n, 100))

    def node(self, path):
        return None


def test_ring_positions_and_seat_mapping():
    assert ring_positions(6) == ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
    assert ring_positions(3) == ["BTN", "SB", "BB"]
    assert ring_positions(9)[0] == "UTG" and ring_positions(9)[-3:] == ["BTN", "SB", "BB"]
    pos = ring_positions(6)
    # button on seat 4: SB 5, BB 0, UTG 1, HJ 2, CO 3
    got = [position_of(s, 4, 6, pos) for s in range(6)]
    assert got == ["BB", "UTG", "HJ", "CO", "BTN", "SB"]
    game = PreflopGame.ring(6, 100)
    assert game.posts == [0, 0, 0, 0, 0.5, 1.0] and game.limp


def test_class_combos_and_multiway_equity():
    assert len(class_combos([1.0] * 169)) == 1326
    aa_only = [0.0] * 169
    aa_only[12 * 13 + 12] = 1.0
    assert len(class_combos(aa_only)) == 6
    rng = random.Random(3)
    every = class_combos([1.0] * 169)
    eq = multi_range_equity(("Ah", "As"), (), [every, every], samples=1500, rng=rng)
    assert abs(eq - equity(("Ah", "As"), (), 2, samples=1500, rng=random.Random(4))) < 0.05
    # against AA only, with one ace in our hand, the opponent holds the last two aces
    vs_aa = multi_range_equity(("Ac", "Kd"), (), [class_combos(aa_only)], samples=500, rng=rng)
    assert vs_aa < 0.2
    # impossible range
    assert multi_range_equity(("Ac", "Ad"), ("Ah", "As", "2c"), [class_combos(aa_only)], rng=rng) is None


def _obs(street, board, actions, players, seat=0, button=5, call=0, pot=30, hole=("Ah", "Ad")):
    legal = LegalActions(call > 0, call == 0, call, 2 * call + 2 if call else 2, 200, call > 0)
    return Observation("h1", seat, hole, board, street, pot, players, button, 1, 2, actions, legal)


def test_multiway_rule_bets_strong_and_folds_weak():
    agent = RingGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(), seed=1)
    players = tuple(
        PlayerView(s, f"p{s}", 190, 0, s in (2, 3, 4), False) for s in range(6)
    )  # seats 0, 1, 5 saw the flop
    pre = tuple(ActionRecord(Street.PREFLOP, s, ActionKind.FOLD, 0, 0, False) for s in (2, 3, 4))
    board = ("Ac", "7d", "2h")
    agent._hand_id = "h1"
    agent._broken = False
    obs = _obs(Street.FLOP, board, pre, players)
    agent._see_flop(obs)
    assert agent._flop_seats == [0, 1, 5] and agent._ip_seat == 5
    assert agent._multiway_action(obs).kind is ActionKind.BET  # top set
    weak = _obs(Street.FLOP, board, pre, players, hole=("9s", "4c"), call=20, pot=50)
    assert agent._multiway_action(weak).kind is ActionKind.FOLD
    assert agent.stats["multiway_decisions"] == 2


def test_six_max_match_runs_on_the_fallback_without_a_tree():
    agent = RingGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(), name="hero", seed=2)
    bots = [
        make_agent(b, name=f"{b}{i}", seed=i)
        for i, b in enumerate(["tag", "lag", "nit", "station", "maniac"])
    ]
    res = run_match([agent, *bots], TableConfig(n_players=6), 5, seed=1)
    assert res.hands == 30
    assert agent.stats["fallback"] > 0 and agent.stats["decisions"] >= agent.stats["fallback"]


def test_wrong_table_size_goes_to_the_fallback():
    agent = RingGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(6), name="hero", seed=2)
    bots = [make_agent("tag", name=f"t{i}", seed=i) for i in range(2)]
    run_match([agent, *bots], TableConfig(n_players=3), 2, seed=1)
    assert agent.stats["wrong_table_size"] > 0


@pytest.mark.skipif(not os.environ.get("APAI_RING_SAVE"), reason="needs GTOpen with a solved ring save")
def test_ring_agent_against_bots_with_gtopen():
    """APAI_RING_SAVE=<save name> GTOPEN_DIR=... pytest tests/test_ring_gto.py"""
    from apai.solvers.gtopen import GTOpenServer

    with GTOpenServer() as client:
        pf = LazyPreflop.load(client, os.environ["APAI_RING_SAVE"])
        agent = RingGtoAgent(
            client, pf, name="hero", seed=0, iterations={Street.FLOP: 20, Street.TURN: 50, Street.RIVER: 50}
        )
        bots = [
            make_agent(b, name=f"{b}{i}", seed=i)
            for i, b in enumerate(["tag", "lag", "nit", "station", "maniac"])
        ]
        run_match([agent, *bots], TableConfig(n_players=6), 4, seed=3)
        assert agent.stats["gto_preflop"] > 0
        assert agent.stats["fallback"] <= agent.stats["decisions"] * 0.2


def test_preflop_situations_six_max():
    from types import SimpleNamespace

    from apai.solvers.preflop import PreflopAction, PreflopNode
    from apai.solvers.preflop_read import situation

    pos = ring_positions(6)
    acts = [
        PreflopAction("Fold", "fold", 0),
        PreflopAction("Limp", "call", 1),
        PreflopAction("R", "raise", 2.5),
    ]

    class Sol:
        game = SimpleNamespace(positions=pos)

        def node(self, path):
            # actor follows preflop order; every node offers fold / limp-call / raise
            return PreflopNode(path, "action", pos[len(path) % 6], actions=acts)

    sol = Sol()
    assert situation(sol, ()) == "open"  # UTG first in
    assert situation(sol, (0, 0)) == "open"  # folds to CO
    assert situation(sol, (1,)) == "vs_limp"  # HJ after a UTG limp
    assert situation(sol, (0, 0, 0, 0, 1)) == "bb_option"  # SB completes, BB
    assert situation(sol, (2,)) == "vs_open" and situation(sol, (2, 2)) == "vs_3bet"


def test_ring_offset_keeps_a_read_per_opponent_and_picks_the_flop_villain():
    from apai.agents.ring_gto import RingOffsetGtoAgent

    agent = RingOffsetGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(), name="hero", seed=5, refresh=4)
    bots = [
        make_agent(b, name=f"{b}{i}", seed=i)
        for i, b in enumerate(["tag", "lag", "nit", "station", "maniac"])
    ]
    run_match([agent, *bots], TableConfig(n_players=6), 2, seed=1, on_hand=agent.observe)
    assert set(agent.reads) == {b.name for b in bots}
    assert all(t.hands == 12 and t.version == 3 for t in agent.reads.values())
    state = agent.reads_state()
    fresh = RingOffsetGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(), name="hero")
    fresh.restore_reads(state)
    assert fresh.reads["station3"].summary() == agent.reads["station3"].summary()

    players = tuple(PlayerView(s, f"p{s}", 190, 0, s not in (0, 3), False) for s in range(6))
    pre = tuple(ActionRecord(Street.PREFLOP, s, ActionKind.FOLD, 0, 0, False) for s in (1, 2, 4, 5))
    agent._hand_id = "h1"
    agent._pf = None
    agent._see_flop(_obs(Street.FLOP, ("Ac", "7d", "2h"), pre, players, seat=0, button=5))
    assert agent.tracker.opponent == "p3" and agent._ip_seat == 3

"""Solver adapter tests.

The unit tests need nothing. The integration tests need a GTOpen server: set
GTOPEN_URL to a running one, or GTOPEN_DIR / GTOPEN_BIN so the tests can
start one (scripts/build_gtopen.sh). Without either they are skipped.
"""

import itertools
import os
from collections import Counter

import pytest

from apai.solvers.preflop import PreflopAction, PreflopNode, translate
from apai.solvers.ranges import NUM_CLASSES, RANKS, SUITS, class_index, class_label, same_combo

DECK = [r + s for r in RANKS for s in SUITS]


def test_class_index_matches_gtopen_layout():
    assert class_index("As", "Ad") == 12 * 13 + 12
    assert class_index("As", "Ks") == 12 * 13 + 11  # suited above the diagonal
    assert class_index("Kd", "As") == 11 * 13 + 12  # offsuit below it
    assert class_index("2c", "3d") == 0 * 13 + 1
    assert [class_label(class_index(*c)) for c in (("As", "Ad"), ("Ks", "As"), ("Kd", "As"))] == [
        "AA",
        "AKs",
        "AKo",
    ]


def test_every_combo_lands_in_one_of_169_classes():
    counts = Counter(class_index(a, b) for a, b in itertools.combinations(DECK, 2))
    assert len(counts) == NUM_CLASSES
    for idx, n in counts.items():
        label = class_label(idx)
        assert n == (6 if len(label) == 2 else 4 if label.endswith("s") else 12), label


def test_same_combo_ignores_card_order():
    assert same_combo("AhKd", "KdAh") and not same_combo("AhKd", "AhKs")


def test_preflop_translation():
    node = PreflopNode(
        (),
        "action",
        "BB",
        [
            PreflopAction("Fold", "fold", 0),
            PreflopAction("Call", "call", 2.5),
            PreflopAction("Raise 7.5", "raise", 7.5),
            PreflopAction("Raise 15", "raise", 15),
            PreflopAction("All-in 100", "jam", 100),
        ],
    )
    assert translate(node, "fold", 0, False) == 0
    assert translate(node, "call", 2.5, False) == 1
    assert translate(node, "raise", 8, False) == 2
    assert translate(node, "raise", 12, False) == 3  # log scale: 12 is nearer 15 than 7.5
    assert translate(node, "raise", 40, False) == 4
    assert translate(node, "raise", 60, True) == 4
    no_raise = PreflopNode(
        (), "action", "SB", [PreflopAction("Fold", "fold", 0), PreflopAction("Call", "call", 100)]
    )
    assert translate(no_raise, "raise", 50, False) == 1


# ------------------------------------------------------------------ integration
@pytest.fixture(scope="module")
def client():
    from apai.solvers.gtopen import GTOpenClient, GTOpenServer, find_binary

    if os.environ.get("GTOPEN_URL"):
        yield GTOpenClient(os.environ["GTOPEN_URL"])
        return
    if find_binary() is None:
        pytest.skip("GTOpen not available (set GTOPEN_URL or GTOPEN_DIR)")
    with GTOpenServer(threads=4) as c:
        yield c


def test_preflop_heads_up_solution(client):
    from apai.solvers.gtopen import PreflopGame
    from apai.solvers.preflop import PreflopSolution

    sol = PreflopSolution.solve(client, PreflopGame.heads_up(100))
    root = sol.node(())
    assert root.kind == "action" and root.actor_pos == "SB"
    kinds = [a.kind for a in root.actions]
    aa = root.probs(class_index("As", "Ah"))
    assert abs(sum(aa) - 1) < 1e-4
    assert aa[kinds.index("fold")] < 0.01
    seven_two = root.probs(class_index("7s", "2h"))
    assert seven_two[kinds.index("fold")] > aa[kinds.index("fold")]
    shares = [
        n for n in sol.nodes.values() if n.export and n.export["eff_stack_bb"] > 0
    ]  # all-in lines: no postflop
    assert shares and all(n.export["range_oop"] and n.export["range_ip"] for n in shares)


def test_river_solve_and_narrowing(client):
    from apai.solvers.postflop import TURN_RIVER_TREE, StreetSolve

    board = ["Qs", "Jh", "2h", "8d"]
    s = StreetSolve.solve(
        client, board, "AA,KK,QQ,JTs,T9s,76s", "AA,KK,AQs,KJs,98s", 20, 80, TURN_RIVER_TREE, 100
    )
    root = s.node(())
    assert root["node_type"] == "action" and root["player"] == 0
    strat = s.strategy((), 0, ("Ah", "As"))
    assert strat and abs(sum(strat) - 1) < 1e-3
    check = next(i for i, a in enumerate(root["actions"]) if a["kind"] == "check")
    call = s.translate(((("action", check)),), "check", 0, False)
    river = ((("action", check)), ("action", call), ("card", "3c"))
    ranges = s.ranges_after(river, [*board, "3c"])
    assert ranges is not None
    assert all("3c" not in r for r in ranges)


def test_gto_agent_plays_heads_up_hands(client):
    from apai.agents import CallingAgent
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.core.types import Street
    from apai.env import TableConfig
    from apai.env.table import Table

    gto = HeadsUpGtoAgent(client, iterations={Street.FLOP: 5, Street.TURN: 30, Street.RIVER: 50})
    table = Table(TableConfig(n_players=2, starting_stack=200))
    for k in range(6):  # Table checks chips are conserved on every hand
        table.play_hand(
            [gto, CallingAgent("caller")] if k % 2 else [CallingAgent("caller"), gto], deck_seed=k
        )
    assert gto.stats["decisions"] > 0
    assert gto.stats["gto_preflop"] > 0


def test_offset_agent_locks_and_resolves(client):
    from apai.agents import CallingAgent
    from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker
    from apai.core.types import Street
    from apai.env import TableConfig
    from apai.env.table import Table
    from apai.features.roles import RoleCounts

    tracker = ReadTracker("caller", refresh=1000, min_chances=5)
    # a read that the opponent never bets and never folds
    tracker._cells = {
        ("postflop", role, sit): RoleCounts([0, 30, 0])
        for role in ("aggressor", "caller", "limped")
        for sit in ("no_bet", "donk", "probe", "facing_bet")
    }
    agent = OffsetGtoAgent(
        client, tracker, trust=0.5, iterations={Street.FLOP: 5, Street.TURN: 30, Street.RIVER: 50}
    )
    table = Table(TableConfig(n_players=2, starting_stack=200))
    for k in range(4):
        table.play_hand(
            [agent, CallingAgent("caller")] if k % 2 else [CallingAgent("caller"), agent], deck_seed=k
        )
    assert agent.stats["offset_locked_nodes"] > 0
    assert sum(agent.stats[f"offset_{s}"] for s in ("flop", "turn", "river")) > 0

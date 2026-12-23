"""River cross-check: the independent evaluator, and poker_solver on GTOpen's trees.

The evaluator tests need nothing. The others need poker_solver (POKER_SOLVER_BIN, see
scripts/build_poker_solver.sh) and GTOpen, and are skipped without them.
"""

import itertools

import numpy as np
import pytest
from phevaluator import evaluate_cards

from apai.solvers.gtopen import GTOpenServer, find_binary
from apai.solvers.postflop import TREES, TURN_RIVER_TREE, StreetSolve
from apai.solvers.river_check import (
    Evaluator,
    PokerSolver,
    RiverNode,
    RiverTree,
    _node_keys,
    check_river,
    find_poker_solver,
    from_street_solve,
    to_config,
)

BOARD = ["Ks", "7d", "2c", "2h", "Ts"]


def bet_or_check_tree(oop, ip, pot=10.0, bet=10.0, w_oop=None, w_ip=None):
    """OOP checks (showdown) or bets once; IP folds or calls."""
    h = pot / 2
    nodes = [
        RiverNode(0, (h, h), None, ["check", "bet"], [1, 2]),
        RiverNode(-1, (h, h)),
        RiverNode(1, (h + bet, h), None, ["fold", "call"], [3, 4]),
        RiverNode(-1, (h + bet, h), folded=1),
        RiverNode(-1, (h + bet, h + bet)),
    ]
    weights = (
        np.array(w_oop or [1.0] * len(oop), float),
        np.array(w_ip or [1.0] * len(ip), float),
    )
    return RiverTree(BOARD, pot, (oop, ip), weights, nodes)


def test_nuts_or_air_game_has_the_textbook_solution():
    # OOP holds the nuts or nothing, IP a bluff catcher; pot-size bet. Equilibrium: bluff
    # half as often as value, call half the time. Then OOP wins 3/4 of the pot.
    tree = bet_or_check_tree(["KhKd", "4c3c"], ["AhAd"])
    ev = Evaluator(tree)
    eq = {0: np.array([[0, 1], [0.5, 0.5]]), 2: np.array([[0.5, 0.5]])}
    got = ev.evaluate(eq)
    assert got.value == pytest.approx(0.75 * 10 - 5)
    assert got.exploit_pct == pytest.approx(0, abs=1e-9)
    assert ev.frequencies(eq, 0) == pytest.approx([0.25, 0.75])
    # never bluffing lets IP fold every time: OOP then wins only half the pot
    honest = {0: np.array([[0, 1.0], [1, 0]]), 2: np.array([[0.5, 0.5]])}
    assert ev.evaluate(honest).best_response[1] == pytest.approx(0)
    assert ev.evaluate(honest).exploit_pct > 1
    lo, hi = ev.evaluate(honest).bracket
    assert lo <= got.value <= hi


def test_value_matches_enumerating_every_deal():
    # overlapping hands and unequal weights, so card removal matters
    rng = np.random.default_rng(3)
    oop, ip = ["KhKd", "AhKh", "4c3c", "AsAd", "7h7c"], ["AhAd", "KhQh", "9c8c", "7h7s"]
    tree = bet_or_check_tree(oop, ip, w_oop=[1, 0.5, 0.25, 0.75, 1], w_ip=[0.5, 1, 1, 0.3])
    s = {0: rng.dirichlet([1, 1], len(oop)), 2: rng.dirichlet([1, 1], len(ip))}
    total = deals = 0.0
    for (i, a), (j, b) in itertools.product(enumerate(oop), enumerate(ip)):
        if {a[:2], a[2:]} & {b[:2], b[2:]}:
            continue
        ra, rb = (evaluate_cards(h[:2], h[2:], *BOARD) for h in (a, b))
        show = (ra < rb) - (ra > rb)
        check, bet = s[0][i]
        fold, call = s[2][j]
        w = tree.weights[0][i] * tree.weights[1][j]
        total += w * (check * 5 * show + bet * (fold * 5 + call * 15 * show))
        deals += w
    assert Evaluator(tree).value(s, s) == pytest.approx(total / deals)


def test_config_and_node_names_follow_poker_solver():
    tree = bet_or_check_tree(["KhKd"], ["AhAd"], pot=10, bet=7.5)
    cfg = to_config(tree)
    assert cfg["pot"] == 10_000
    assert [n["contrib"] for n in cfg["tree"]] == [[0, 0], [0, 0], [7500, 0], [7500, 0], [7500, 7500]]
    assert [n["winner"] for n in cfg["tree"]] == [-1, -1, -1, 0, -1]
    assert _node_keys(cfg) == ["root", "c", "b7500", "b7500/f", "b7500/c"]


# ----------------------------------------------------------------- integration
@pytest.fixture(scope="module")
def poker_solver():
    if find_poker_solver() is None:
        pytest.skip("poker_solver not available (set POKER_SOLVER_BIN)")
    return PokerSolver()


def test_poker_solver_finds_the_textbook_solution(poker_solver):
    tree = bet_or_check_tree(["KhKd", "4c3c", "5c3h"], ["AhAd"], w_oop=[1, 1, 0])  # one unused hand
    got = poker_solver.solve(tree, target_exploit_pct=0.01)
    ev = Evaluator(tree)
    assert got.strategy[0][0, 1] == pytest.approx(1, abs=0.01)
    assert got.strategy[0][1, 1] == pytest.approx(0.5, abs=0.02)
    assert got.strategy[2][0, 1] == pytest.approx(0.5, abs=0.02)
    assert got.exploit_pct == pytest.approx(ev.evaluate(got.strategy).exploit_pct, abs=0.005)


@pytest.fixture(scope="module")
def client():
    if find_binary() is None:
        pytest.skip("GTOpen not available (set GTOPEN_DIR or GTOPEN_BIN)")
    with GTOpenServer(threads=4) as c:
        yield c


OOP = "TT,99,88,77,66,55,44,AQs,AJs,ATs,KQ,KJ,KTs,QJ,QTs,JTs,T9s,98s,87s,76s,65s"
IP = "AA,KK,QQ,JJ,TT:0.5,AK,AQ:0.75,KQs,KJs,QJs,JTs,T9s:0.75,98s,76s:0.5"


@pytest.mark.parametrize("tree", ["default", "pokernow", "multi_allin"])
def test_gtopen_and_poker_solver_agree(client, poker_solver, tree):
    solve = StreetSolve.solve(client, BOARD, OOP, IP, 60, 340, TREES[tree][1], 300)
    check = check_river(solve, poker_solver)
    assert check.problems() == []
    assert check.gtopen.exploit_pct == pytest.approx(solve.status["exploit_pct"], abs=0.01)
    assert check.gtopen.exploit_pct < 0.5 and check.other.exploit_pct < 0.15


def test_a_wrong_claim_is_reported(client, poker_solver):
    solve = StreetSolve.solve(client, BOARD, OOP, IP, 60, 340, TURN_RIVER_TREE, 300)
    solve.status = {**solve.status, "exploit_pct": 3.0}
    assert any("GTOpen claims" in p for p in check_river(solve, poker_solver).problems())
    _, strategy = from_street_solve(solve)
    assert all(np.allclose(s.sum(axis=1), 1) for s in strategy.values())

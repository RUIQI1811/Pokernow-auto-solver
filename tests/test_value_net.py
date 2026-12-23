"""The turn value network and the flop solver around it (needs PyTorch; no solver binary)."""

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from apai.agents.hand_strength import evaluate_cards  # noqa: E402
from apai.solvers import value_net as vn  # noqa: E402


def test_hand_scores_order_hands_like_the_evaluator():
    rng = np.random.default_rng(3)
    boards = np.array([rng.choice(52, 5, replace=False) for _ in range(6)])
    boards[0] = [vn.CARD_INDEX[c] for c in ("2c", "3c", "4c", "5c", "Ac")]  # straight flush on board
    boards[1] = [vn.CARD_INDEX[c] for c in ("9c", "9d", "9h", "Kc", "Kd")]
    for board, row in zip(boards, vn.hand_scores(boards), strict=True):
        cards = [vn.CARDS[c] for c in board]
        live = np.flatnonzero(row >= 0)
        assert len(live) == 47 * 46 // 2
        ref = np.array([-evaluate_cards(vn.CARDS[a], vn.CARDS[b], *cards) for a, b in vn.HOLE[live]])
        order = lambda x: np.unique(x, return_inverse=True)[1]  # noqa: E731
        assert np.array_equal(order(row[live]), order(ref))


def test_range_text_round_trip():
    w = vn.parse_range("AA,AKs:0.5,72o:0.25,Td9d:0.1")
    assert w[vn.combo_id("AcAd")] == 1 and w[vn.combo_id("KhAh")] == 0.5
    assert w[vn.combo_id("7h2d")] == 0.25 and w[vn.combo_id("7h2h")] == 0
    assert (w > 0).sum() == 6 + 4 + 12 + 1
    assert np.allclose(vn.parse_range(vn.format_range(w)), w)


@pytest.fixture(scope="module")
def board():
    return vn.FlopBoard(["Kh", "7d", "2c"])


def test_equity_matrix(board):
    at = {vn.COMBOS[i]: k for k, i in enumerate(board.live)}
    i, j, t = at["AsAc"], at["QsQc"], board.turns.index(vn.CARD_INDEX["3s"])
    cards = ["Kh", "7d", "2c", "3s"]
    dead = {*cards, "As", "Ac", "Qs", "Qc"}
    rivers = [c for c in vn.CARDS if c not in dead]
    wins = sum(evaluate_cards("As", "Ac", *cards, r) < evaluate_cards("Qs", "Qc", *cards, r) for r in rivers)
    assert float(board.equity[t, i, j]) == pytest.approx(wins / 44, abs=1e-5)
    assert float(board.equity[t, j, i]) == pytest.approx(1 - wins / 44, abs=1e-5)
    assert float(board.equity[t, i, at["KsAs"] if "KsAs" in at else at["AsKs"]]) == 0  # both hold the As


def small_ranges():
    return vn.parse_range("AA,KK,KQs,87s,QJs,54s"), vn.parse_range("AKs,AKo,77,A7s,JTs,65s")


@pytest.mark.parametrize("use_net", [False, True])
def test_flop_solve_values_add_up_to_the_pot(board, use_net):
    torch.manual_seed(0)
    net = vn.TurnNet(k=16, width=32, depth=1).eval() if use_net else None
    s = vn.FlopNetSolve(board, small_ranges(), 5.0, 97.5, net, [33], [100]).run(5)
    _, value = s._sweep(s.average)
    dealt = float(s.range[0] @ board.compat @ s.range[1])
    total = sum(float(value[0][p] @ s.range[p]) for p in (0, 1))
    assert total / dealt == pytest.approx(5.0, rel=1e-3)


def test_checked_down_solve_is_close_to_unexploitable(board):
    """With a fixed game behind the flop, CFR must converge: neither player gains by deviating."""
    s = vn.FlopNetSolve(board, small_ranges(), 5.0, 97.5, None, [33], [100]).run(200)
    dealt = float(s.range[0] @ board.compat @ s.range[1])
    _, value = s._sweep(s.average)
    for p in (0, 1):
        best = best_response(s, p)
        gain = (best - float(value[0][p] @ s.range[p])) / dealt
        assert -1e-3 < gain < 0.02 * 5.0


def best_response(s, p):
    """Player p's value when he plays every hand perfectly against the average strategy."""
    sigma = {i: s.average(i) for i in s.regret}
    mine = [i for i in s.regret if s.nodes[i].player == p]
    best = None
    # his decisions are few: improve them one at a time, last first, until nothing changes
    for _ in range(len(mine) + 1):
        _, value = s._sweep(lambda i: sigma[i])
        for i in mine:
            v = value[i, "actions"]
            sigma[i] = (v == v.max(0, keepdim=True).values).float()
            sigma[i] /= sigma[i].sum(0)
        best = float(value[0][p] @ s.range[p])
    _, value = s._sweep(lambda i: sigma[i])
    return max(best, float(value[0][p] @ s.range[p]))


def test_tree_has_the_actions_of_flop_tree():
    nodes = vn.flop_tree(5.0, 97.5, [33], [100], 1)
    assert nodes[0].actions == ("check", "bet")
    assert sum(n.kind == "leaf" for n in nodes) == 5
    raised = [n for n in nodes if n.actions == ("fold", "call")]
    assert len(raised) == 2 and max(raised[0].put) == pytest.approx(1.65 + 8.3)
    with pytest.raises(ValueError):
        vn.flop_tree(45.0, 77.5, [33], [100], 1)


def test_zero_sum():
    v = torch.rand(3, 2, 10)
    mass = torch.rand(3, 1, 10).expand(3, 2, 10).clone()
    mass[:, 1] = mass[:, 1].flip(-1)
    out = vn.zero_sum(v, mass)
    share = mass / mass.sum(-1, keepdim=True)
    assert torch.allclose((out * share).sum((1, 2)), torch.ones(3), atol=1e-5)
    assert len(list(itertools.chain(out))) == 3

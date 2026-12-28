"""Three-player turn solver and value network. The solver's tests need its library
(scripts/build_multiway_cfr.sh), the network's PyTorch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from apai.solvers import multiway_cfr as mc  # noqa: E402
from apai.solvers import multiway_net as mn  # noqa: E402
from apai.solvers import value_net as vn  # noqa: E402

needs_lib = pytest.mark.skipif(mc.library_path() is None, reason="multiway_cfr library not built")
RANGES = ["AA,KK,AKs,76s,55:0.5", "QQ,JJ,AKs,T9s,55", "KQs,KK,99,A5s,76s"]


def ids(text: str) -> list[int]:
    return [vn.CARD_INDEX[text[i : i + 2]] for i in range(0, len(text), 2)]


def ranges() -> np.ndarray:
    return np.stack([vn.parse_range(r) for r in RANGES])


def brute_check_down(board: list[int], w: np.ndarray, p: int, hand: int) -> float:
    """Share of the pot ``hand`` wins with no betting, over every deal that shares no card."""
    q, r = (p + 1) % 3, (p + 2) % 3
    rivers = [c for c in range(52) if c not in board and vn.HAS[hand, c] == 0]
    scores = vn.hand_scores(np.array([[*board, c] for c in rivers]))
    won = dealt = 0.0
    for a in np.flatnonzero(w[q]):
        for b in np.flatnonzero(w[r]):
            if not (vn.COMPAT[hand, a] and vn.COMPAT[hand, b] and vn.COMPAT[a, b]):
                continue
            s = scores[:, [hand, a, b]]
            s = s[(s >= 0).all(1)]
            if not len(s):
                continue
            top = s.max(1, keepdims=True)
            won += w[q, a] * w[r, b] * ((s[:, 0] == top[:, 0]) / (s == top).sum(1)).sum()
            dealt += w[q, a] * w[r, b] * len(s)
    return won / dealt


@needs_lib
def test_checked_down_values_match_brute_force():
    board = ids("Kh7d2c9s")
    w = ranges() * (vn.HAS[:, board].sum(1) == 0)
    no_bets = mc.Shape(bets=[[], [], []], raises=[[], [], []])
    s = mc.MultiwayCfr(board, w, 1.0, 10.0, no_bets).run(1)
    v = s.values()
    for p, hand in (
        (0, "AcAd"),
        (0, "7s6s"),
        (1, "TsTc"),
        (1, "Ts9d"),
        (1, "Tc9c"),
        (2, "9c9d"),
        (2, "KsQs"),
    ):
        i = vn.combo_id(hand)
        if w[p, i] > 0:  # small ranges full of shared cards: the worst case for the approximation
            assert v[p, i] == pytest.approx(brute_check_down(board, w, p, i), abs=0.03), hand
    down = s.equity()
    i = vn.combo_id("AcAd")
    assert 0 < down[0, 0, i] < 1 and down[0, 1, i] > 0


@needs_lib
def test_solve_converges_and_splits_the_pot():
    wide = np.stack([vn.HAS[:, c : c + 28].sum(1) > 1 for c in (24, 16, 8)]).astype(np.float32)
    s = mc.MultiwayCfr(ids("Kh7d2c9s"), wide, 10.0, 40.0).run(60)
    assert s.gaps().max() < 0.5
    v, m = np.nan_to_num(s.values()), s.mass()
    assert ((v * m).sum(1) / m.sum(1)).sum() == pytest.approx(10.0, abs=0.1)
    assert [a for a, _ in s.node().actions] == ["check", "bet"]
    assert s.node().actions[1][1] == pytest.approx(6.6)


@needs_lib
def test_a_locked_decision_stays_and_costs_its_player():
    args = (ids("Kh7d2c9s"), ranges(), 10.0, 40.0)
    free = mc.MultiwayCfr(*args).run(60)
    s = mc.MultiwayCfr(*args)
    always_bet = np.zeros((2, vn.N), np.float32)
    always_bet[1] = 1
    s.lock(0, always_bet)
    s.run(60)
    assert np.allclose(s.strategy(0)[1, s.hands], 1)
    m = free.mass()[0]
    ev = [float((np.nan_to_num(x.values()[0]) * m).sum() / m.sum()) for x in (free, s)]
    assert ev[1] < ev[0]


@needs_lib
def test_two_players_left():
    s = mc.MultiwayCfr(ids("Kh7d2c9s"), ranges(), 10.0, 40.0, live=(True, False, True)).run(40)
    v = np.nan_to_num(s.values())
    assert np.allclose(v[1], 0)
    assert s.node().player == 0 and s.node(s.node().children[0]).player == 2


@pytest.fixture(scope="module")
def flop():
    return vn.FlopBoard(["Kh", "7d", "2c"])


def solve(flop, net=None, pair=None, w=None, **kw):
    return mn.MultiFlopNetSolve(flop, ranges() if w is None else w, 7.5, 97.5, net, pair, **kw)


def test_flop_values_add_up(flop):
    torch.manual_seed(0)
    everything = np.ones((3, vn.N), np.float32)
    for net, pair in ((None, None), (mn.MultiTurnNet(k=8, width=16), vn.TurnNet(k=8, width=16))):
        s = solve(flop, net, pair, everything).run(3)
        reach, value = s.sweep(s.average)
        total = float((value[0] * s.range).sum())
        dealt = float((s._mass(s.range) * s.range).sum(1).mean())
        # opponents that share a card are taken out on average, so not exact
        assert total / dealt == pytest.approx(7.5, rel=0.01)


def test_checked_down_flop_folds_nothing_strong(flop):
    s = solve(flop).run(30)
    facing = s.nodes[0].children[1]  # the first player bet
    assert s.nodes[facing].names == ["fold", "call", "raise"]
    play = s.strategy(facing)
    hand = {vn.combo_id(c): x[0] for c, x in play.items()}
    assert hand[vn.combo_id("AsKs")] < 0.2 < hand[vn.combo_id("Ts9s")]


@needs_lib
def test_both_trees_are_the_same():
    ours = mn.flop_tree(7.5, 97.5, mc.Shape())
    s = mc.MultiwayCfr(ids("Kh7d2c"), ranges() * 0 + vn.parse_range("AA,QQ"), 7.5, 97.5)

    def walk(i, j):
        a, b = ours[i], s.node(j)
        assert (a.kind == "action") == (b.kind == "action") and a.live == b.live
        if a.kind == "action":
            assert a.player == b.player and a.names == [n for n, _ in b.actions]
            for x, y in zip(a.children, b.children, strict=True):
                walk(x, y)

    walk(0, 0)


def test_bonus_pulls_play_into_a_line(flop):
    plain, bent = solve(flop).run(20), solve(flop, bonus={(0, 1): 5.0}).run(20)
    w = plain.range[0] / plain.range[0].sum()
    assert float(bent.average(0)[1] @ w) > float(plain.average(0)[1] @ w) + 0.2

"""The read's fold share as a function of the bet size (apai.modeling.fold_curve)."""

import json

import numpy as np
import pytest

from apai.agents.offset_gto import ReadTracker
from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, HandHistory, Street
from apai.features.decisions import AGGRESSIVE, FOLD
from apai.modeling.fold_curve import SLOPE, FoldCurve, pot_odds
from apai.solvers.locking import VillainNode, apply_locks, range_freqs

CELL = ("river", "caller", "facing_bet")


def _counts(level, slope, sizes, n=400):
    curve = FoldCurve({CELL: level}, level, slope)
    return {CELL: {pot_odds(s): [round(n * curve.fold(CELL, s)), n] for s in sizes}}


def test_learns_the_slope_from_the_sizes_seen_and_predicts_the_others():
    true = FoldCurve({CELL: 0.2}, 0.2, 1.6)
    fit = FoldCurve.fit(_counts(0.2, 1.6, [0.33, 0.75, 1.5]))
    for size in (0.08, 0.5, 3.0):
        assert fit.fold(CELL, size) == pytest.approx(true.fold(CELL, size), abs=0.04)


def test_one_size_only_keeps_the_prior_slope():
    fit = FoldCurve.fit(_counts(0.0, 1.0, [0.75]))
    assert fit.slope == pytest.approx(SLOPE, abs=0.05)
    assert fit.fold(CELL, 0.75) == pytest.approx(0.5, abs=0.02)
    assert fit.fold(CELL, 0.08) < 0.15 < 0.7 < fit.fold(CELL, 2.0)


def test_never_folds_less_to_a_bigger_bet():
    odd = {CELL: {pot_odds(0.33): [350, 400], pot_odds(2.0): [20, 400]}}
    fit = FoldCurve.fit(odd)
    assert fit.slope == 0.0


def test_other_cells_share_the_slope_and_an_unseen_cell_gets_his_average():
    data = _counts(0.5, 1.8, [0.2, 0.75, 2.0])
    turn = ("turn", "caller", "facing_bet")
    data[turn] = {pot_odds(0.66): [2, 10]}
    fit = FoldCurve.fit(data)
    assert fit.fold(turn, 2.0) > fit.fold(turn, 0.2) + 0.3
    assert fit.fold(("flop", "caller", "facing_bet"), 0.75) == pytest.approx(
        1 / (1 + np.exp(-fit.mean)), abs=1e-9
    )
    assert FoldCurve.fit({}).fold(CELL, 0.75) == pytest.approx(0.38, abs=0.01)


def _hand(i, bet, answer):
    """a raises preflop, b calls; flop: b checks, a bets ``bet`` into 12, b answers."""
    acts = [
        (Street.PREFLOP, 0, K.POST_SB, 1),
        (Street.PREFLOP, 1, K.POST_BB, 2),
        (Street.PREFLOP, 0, K.RAISE, 5),
        (Street.PREFLOP, 1, K.CALL, 4),
        (Street.FLOP, 1, K.CHECK, 0),
        (Street.FLOP, 0, K.BET, bet),
        (Street.FLOP, 1, answer, bet if answer is K.CALL else 0),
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


def _tracker(**kw):
    """b folds 1 in 6 to a 1/4-pot bet and 5 in 6 to a double-pot bet."""
    tr = ReadTracker("b", refresh=60, fold_curve=True, **kw)
    for i in range(60):
        big, k = i % 2, (i // 2) % 6
        fold = k < 5 if big else k == 0
        tr.observe(_hand(i, 24 if big else 3, K.FOLD if fold else K.CALL))
    return tr


def test_tracker_read_follows_the_size_faced():
    read = _tracker().sized_targets()
    small, big = (read("flop", "caller", "facing_bet", s) for s in (0.25, 2.0))
    assert small.sum() == pytest.approx(1) and big.sum() == pytest.approx(1)
    assert small[FOLD] < 0.35 and big[FOLD] > 0.65
    assert read("flop", "aggressor", "facing_bet", 0.5) is None  # never seen there: no read


def test_off_by_default_and_no_read_before_the_first_refresh():
    tr = _tracker()
    tr.fold_curve = False
    assert tr.sized_targets() is None
    assert ReadTracker("b", fold_curve=True).sized_targets() is None


def test_saved_reads_keep_the_sizes_and_older_ones_still_load():
    tr = _tracker()
    state = json.loads(json.dumps(tr.state()))
    new = ReadTracker("b", refresh=60, fold_curve=True)
    new.restore(state)
    args = ("flop", "caller", "facing_bet", 2.0)
    assert np.allclose(new.sized_targets()(*args), tr.sized_targets()(*args))
    old = {k: v for k, v in state.items() if "facing" not in k}
    legacy = ReadTracker("b", refresh=60, fold_curve=True)
    legacy.restore(old)
    read = legacy.sized_targets()
    assert read("flop", "caller", "facing_bet", 0.08)[FOLD] < read(*args)[FOLD]


def test_locks_use_the_size_each_node_faces():
    class Client:
        locks = []

        def _call(self, method, path, body):
            self.locks.append(body["mode"])

    kinds, cur = ["fold", "call", "raise"], np.array([0.4, 0.5, 0.1])
    nodes = [VillainNode((("action", i),), kinds, cur, CELL, 1.0, s) for i, s in enumerate((0.08, 2.0))]
    nodes.append(VillainNode((), ["check", "bet"], np.array([0.5, 0.5]), ("river", "caller", "donk")))
    c = Client()
    rep = apply_locks(
        c,
        nodes,
        lambda *cell: None,
        check=0,
        sized_targets=lambda st, role, sit, s: np.array([0.7, 0.2, 0.1] if s > 1 else [0.1, 0.8, 0.1]),
    )
    assert (rep.locked, rep.frozen) == (2, 1)
    assert [round(x["freqs"][0], 3) for x in c.locks[:2]] == [0.1, 0.7]
    assert c.locks[2] == {"kind": "freeze"} and c.locks[0]["freqs"][AGGRESSIVE] == pytest.approx(0.1)


def _raised_hand(i, answer):
    """As :func:`_hand`, but b bets 6 into 12, a raises to 24 and b answers the raise."""
    h = _hand(i, 6, K.CALL)
    h.actions[4:] = [
        ActionRecord(Street.FLOP, 1, K.BET, 6, 0),
        ActionRecord(Street.FLOP, 0, K.RAISE, 24, 0),
        ActionRecord(Street.FLOP, 1, answer, 18 if answer is K.CALL else 0, 0),
    ]
    return h


def _folds_to_bets_not_raises(raises, **kw):
    tr = ReadTracker("b", refresh=60, **kw)
    for i in range(60 - raises):
        tr.observe(_hand(i, 9, K.FOLD if i % 10 < 7 else K.CALL))
    for i in range(raises):
        tr.observe(_raised_hand(100 + i, K.CALL))
    return tr


def test_raise_reads_keep_folds_to_bets_out_of_the_answer_to_a_raise():
    cell = ("flop", "caller", "facing_raise")
    old, new = (_folds_to_bets_not_raises(10, fold_curve=True, raise_reads=on) for on in (False, True))
    assert old.targets()(*cell)[FOLD] > 0.4  # 10 raises are too few: borrowed from bets
    assert new.targets()(*cell) is None  # no read, so he stays at the solved strategy
    old, new = (_folds_to_bets_not_raises(25, fold_curve=True, raise_reads=on) for on in (False, True))
    assert new.targets()(*cell)[FOLD] < 0.1
    assert new.sized_targets()(*cell, 0.75)[FOLD] < old.sized_targets()(*cell, 0.75)[FOLD]
    # another street has no raises of its own: it borrows from raises, never from bets
    assert new.targets()("turn", "caller", "facing_raise")[FOLD] < 0.1
    assert new.targets()("turn", "caller", "facing_bet")[FOLD] > 0.5


def test_facing_an_all_in_the_raising_share_calls():
    kinds, cur, read = ["fold", "call"], np.array([0.5, 0.5]), np.array([0.4, 0.4, 0.2])
    assert range_freqs(kinds, cur, read) == pytest.approx([0.5, 0.5])
    assert range_freqs(kinds, cur, read, raise_to_call=True) == pytest.approx([0.4, 0.6])

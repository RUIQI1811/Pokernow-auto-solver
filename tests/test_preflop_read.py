import numpy as np
import pytest
from test_offset_gto import _hand

from apai.agents.offset_gto import ReadTracker
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.solvers.preflop import PreflopAction, PreflopNode, PreflopSolution
from apai.solvers.preflop_read import (
    COMBOS,
    STRENGTH,
    fit_by_strength,
    range_string,
    read_ranges,
    situation,
    villain_reach,
)
from apai.solvers.ranges import NUM_CLASSES, class_index

AA, KK, K72 = class_index("As", "Ah"), class_index("Ks", "Kh"), class_index("7s", "2h")


def _mix(*shares):
    """Strategy (action-major, flat) where every class plays ``shares``."""
    return [s for s in shares for _ in range(NUM_CLASSES)]


def _solution():
    """HU: SB folds / limps / raises; BB (vs raise) folds / calls / 3-bets; then the flop."""
    A = PreflopAction
    root = PreflopNode(
        (), "action", "SB", [A("Fold", "fold", 0), A("Limp", "call", 1), A("Raise", "raise", 2.5)]
    )
    root.strategy = _mix(0.02, 0.5, 0.48)
    bb = PreflopNode(
        (2,), "action", "BB", [A("Fold", "fold", 0), A("Call", "call", 2.5), A("Raise", "raise", 8)]
    )
    bb.strategy = _mix(0.15, 0.7, 0.15)
    flop = PreflopNode((2, 1), "pot_share", None)
    flop.export = {"oop_pos": "BB", "ip_pos": "SB", "range_oop": "GTO_BB", "range_ip": "GTO_SB"}
    return PreflopSolution(None, {n.path: n for n in (root, bb, flop)}, {})


def test_fit_hits_target_in_strength_order():
    gto = np.array(_mix(0.02, 0.5, 0.48)).reshape(3, NUM_CLASSES)
    mass = COMBOS.copy()
    target = [0.8, 0.15, 0.05]  # a tight player: folds 80%
    s = fit_by_strength(gto, ["fold", "call", "raise"], mass, target)
    assert np.allclose(s.sum(0), 1)
    shares = (s * mass).sum(1) / mass.sum()
    assert np.allclose(shares, target, atol=1e-9)
    assert s[AGGRESSIVE, AA] == 1 and s[FOLD, K72] == 1
    # stronger hands never continue less than weaker ones
    cont = 1 - s[FOLD]
    order = np.argsort(-STRENGTH)
    assert np.all(np.diff(cont[order]) <= 1e-12)


def test_fit_splits_raise_sizes_like_gto_and_respects_legality():
    gto = np.array(_mix(0.5, 0.3, 0.2)).reshape(3, NUM_CLASSES)  # check, raise small, jam
    s = fit_by_strength(gto, ["check", "raise", "jam"], COMBOS.copy(), [0.3, 0.4, 0.3])
    # no fold here: the fold share goes to the legal groups
    shares = (s * COMBOS).sum(1) / COMBOS.sum()
    assert shares[0] == pytest.approx(0.4 / 0.7)
    assert s[1, AA] == pytest.approx(0.6) and s[2, AA] == pytest.approx(0.4)


def test_villain_reach_and_ranges():
    sol = _solution()
    assert situation(sol, ()) == "open" and situation(sol, (2,)) == "vs_open"
    tight = {"vs_open": np.array([0.8, 0.15, 0.05])}
    r = villain_reach(sol, (2, 1), "BB", tight.get)
    # BB called: the hands between the 3-bet top 5% and the folded 80%
    called = (r * COMBOS).sum() / COMBOS.sum()
    assert called == pytest.approx(0.15)
    assert r[AA] == 0 and r[K72] == 0 and r[KK] == 0  # KK 3-bets, 72o folds
    oop, ip = read_ranges(sol, (2, 1), "BB", tight.get)
    assert ip == "GTO_SB" and oop != "GTO_BB" and "AA" not in oop.split(",")
    # no read on any of his decisions: GTO range
    assert villain_reach(sol, (2, 1), "SB", tight.get) is None
    assert read_ranges(sol, (2, 1), "SB", tight.get) is None


def test_range_string_scales_to_one():
    r = np.zeros(NUM_CLASSES)
    r[AA], r[KK] = 0.5, 0.25
    assert range_string(r) == "KK:0.5,AA"


def test_tracker_keeps_preflop_cells():
    tr = ReadTracker("b", refresh=3, min_chances=2)
    for i in range(3):
        tr.observe(_hand(i))
    s = tr.summary()
    assert s["preflop/preflop/vs_open"] == [0, 3, 0]
    pt = tr.preflop_targets()
    assert pt("vs_open")[PASSIVE] > 0.5
    assert pt("open") is None
    # postflop reads are unchanged by the preflop cells
    assert "postflop/preflop/vs_open" not in s

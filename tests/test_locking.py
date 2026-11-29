import numpy as np
import pytest

from apai.solvers.locking import range_freqs


def test_range_freqs_splits_aggressive_mass_like_the_solved_sizes():
    kinds = ["fold", "call", "raise", "raise"]
    current = np.array([0.4, 0.4, 0.15, 0.05])
    out = range_freqs(kinds, current, np.array([0.2, 0.5, 0.3]))
    assert out == pytest.approx([0.2, 0.5, 0.225, 0.075])


def test_range_freqs_drops_illegal_fold_and_renormalises():
    out = range_freqs(["check", "bet", "bet"], np.array([0.7, 0.3, 0.0]), np.array([0.5, 0.25, 0.25]))
    # no fold with nothing to call: check / bet 0.5 / 0.5, bet mass all on the size in use
    assert out == pytest.approx([0.5, 0.5, 0.0])


def test_range_freqs_spreads_evenly_when_the_solver_never_bets():
    out = range_freqs(["check", "bet", "bet"], np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.6, 0.4]))
    assert out == pytest.approx([0.6, 0.2, 0.2])


def test_range_freqs_refuses_targets_with_no_legal_mass():
    with pytest.raises(ValueError):
        range_freqs(["fold", "call"], np.array([0.5, 0.5]), np.array([0.0, 0.0, 1.0]))


def test_spread_takes_cards_across_the_deck():
    from apai.solvers.locking import spread

    cards = [f"{r}{s}" for r in "23456789TJQKA" for s in "cdhs"]
    assert spread(cards, None) == cards and spread(cards, 60) == cards
    got = spread(cards, 4)
    assert len(got) == 4 and len(set(got)) == 4
    assert {c[0] for c in got} == {"3", "6", "T", "K"}  # not just the deuces

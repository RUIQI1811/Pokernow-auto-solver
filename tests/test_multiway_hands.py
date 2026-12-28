import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multiway_hands import compare, multiway  # noqa: E402


def hand(index, folds, won, board=("As", "Kd", "2c"), post_folds=()):
    players = ["hero", "a", "b", "c"]
    return {
        "index": index,
        "players": players,
        "hole_cards": {"0": ["Qh", "Qs"]},
        "board": list(board),
        "actions": [["preflop", s, "fold", 0, 0, False] for s in folds]
        + [["flop", s, "fold", 0, 0, False] for s in post_folds],
        "payoffs": [won, -won, 0, 0],
    }


def test_multiway_counts_players_who_see_the_flop():
    assert multiway(hand(0, [3], 0))
    assert multiway(hand(0, [3], 0, post_folds=[1, 2]))  # a fold on the flop comes later
    assert not multiway(hand(0, [2, 3], 0))  # heads-up
    assert not multiway(hand(0, [0], 0))  # without the hero
    assert not multiway(hand(0, [3], 0, board=()))


def test_compare_splits_the_difference():
    a = {0: hand(0, [3], 0), 1: hand(1, [2, 3], 0), 4: hand(4, [3], 10), 5: hand(5, [], 0)}
    b = {0: hand(0, [3], 8), 1: hand(1, [2, 3], 4), 4: hand(4, [3], 6), 5: hand(5, [], 0), 9: hand(9, [], 99)}
    r = compare(a, b)
    assert (r["hands"], r["multiway_hands"]) == (4, 3)
    assert r["bb_per_multiway_hand"] == pytest.approx((4 - 2 + 0) / 3)
    assert r["multiway_bb_per_100"] == pytest.approx(100 * 2 / 4)
    assert r["total_bb_per_100"] == pytest.approx(100 * 4 / 4)

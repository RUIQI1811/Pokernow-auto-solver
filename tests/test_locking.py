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


def test_nearest_in_box_keeps_a_point_inside_and_clips_one_outside():
    from apai.solvers.locking import nearest_in_box

    lo, hi = np.array([0.0, 0.5, 0.0]), np.array([0.3, 1.0, 0.4])
    inside = np.array([0.2, 0.6, 0.2])
    assert np.allclose(nearest_in_box(inside, lo, hi), inside)
    # solved folds 50%, the read says at most 30%: fold goes to the box edge, the rest shifts evenly
    out = nearest_in_box(np.array([0.5, 0.4, 0.1]), lo, hi)
    assert np.isclose(out.sum(), 1) and np.isclose(out[0], 0.3)
    assert np.all(out >= lo - 1e-9) and np.all(out <= hi + 1e-9)
    assert out[1] >= 0.5
    assert nearest_in_box(inside, np.array([0.5, 0.5, 0.5]), np.ones(3)) is None  # empty box


def test_apply_locks_with_bounds_moves_only_to_the_box_edge_and_gates_the_rest():
    from apai.solvers.locking import VillainNode, apply_locks

    calls = []

    class Client:
        def _call(self, method, path, body):
            calls.append((path, body))
            return {}

    # node A: solved folds 50% to a bet; the read (box) says 0-20%  -> locked at the edge
    # node B: solved folds 15%; already inside the box -> frozen as solved
    a = VillainNode(
        (("action", 0),),
        ["fold", "call", "raise"],
        np.array([0.5, 0.4, 0.1]),
        ("flop", "caller", "facing_bet"),
    )
    b = VillainNode(
        (("action", 1),),
        ["fold", "call", "raise"],
        np.array([0.15, 0.7, 0.15]),
        ("flop", "caller", "facing_bet"),
    )
    read = np.array([0.1, 0.8, 0.1])
    box = (np.array([0.0, 0.6, 0.0]), np.array([0.2, 1.0, 0.25]))
    rep = apply_locks(Client(), [a, b], lambda *c: read, check=0, bounds=lambda *c: box)
    assert (rep.locked, rep.gated, rep.frozen) == (1, 1, 1)
    freqs = calls[0][1]["mode"]["freqs"]
    assert np.isclose(freqs[0], 0.2)  # fold only down to the box edge, not to the read's 10%
    assert calls[1][1]["mode"] == {"kind": "freeze"}


def test_villain_nodes_tag_the_size_faced_when_the_pot_is_given():
    from apai.solvers.locking import villain_nodes

    # flop root (pot 12, each has put 6): OOP villain (0) checks, IP hero bets 9 (3/4 pot)
    # or 30 (all in): villain then faces a bet of that size
    put = {
        (): [6, 6],
        ((0,)): [6, 6],
        ((0, 0)): [6, 15],
        ((0, 1)): [6, 36],
    }
    tree = {
        (): {"node_type": "action", "player": 0, "street": 0, "actions": [{"kind": "check"}]},
        (0,): {
            "node_type": "action",
            "player": 1,
            "street": 0,
            "actions": [{"kind": "bet"}, {"kind": "bet"}],
        },
        (0, 0): {
            "node_type": "action",
            "player": 0,
            "street": 0,
            "actions": [{"kind": "fold"}, {"kind": "call"}],
        },
        (0, 1): {
            "node_type": "action",
            "player": 0,
            "street": 0,
            "actions": [{"kind": "fold"}, {"kind": "call"}],
        },
    }

    class Client:
        def _call(self, method, path, body):
            key = tuple(s["index"] for s in body["path"])
            if key not in tree:
                return {"node_type": "terminal"}
            raw = dict(tree[key], put=put[key])
            n = len(raw["actions"])
            raw["players"] = [{"hands": [{"strategy": [1 / n] * n, "weight": 1, "reach": 1}]}] * 2
            return raw

    cells = [nd.cell for nd in villain_nodes(Client(), 0, None, pot=12)]
    assert cells == [
        ("flop", "limped", "no_bet"),
        ("flop", "limped", "facing_bet@75"),
        ("flop", "limped", "facing_bet@allin"),
    ]
    plain = [nd.cell for nd in villain_nodes(Client(), 0, None)]
    assert plain[1] == ("flop", "limped", "facing_bet")


def test_relative_reads_keep_bigger_bets_folded_to_more():
    from apai.solvers.locking import VillainNode, apply_locks, relative_targets

    kinds = ["fold", "call", "raise"]
    small = VillainNode(
        (("action", 0),), kinds, np.array([0.2, 0.7, 0.1]), ("flop", "caller", "facing_bet"), 3.0
    )
    big = VillainNode(
        (("action", 1),), kinds, np.array([0.5, 0.45, 0.05]), ("flop", "caller", "facing_bet"), 1.0
    )
    # the read folds half as often as the reach-weighted solved average (0.275)
    read = np.array([0.1375, 0.79375, 0.06875])
    rel = relative_targets([small, big], lambda *c: read)
    ts, tb = rel[id(small)], rel[id(big)]
    assert np.isclose(ts.sum(), 1) and np.isclose(tb.sum(), 1)
    assert ts[0] < 0.2 and tb[0] < 0.5  # folds less than equilibrium at both sizes
    assert tb[0] > ts[0] + 0.15  # but still clearly more to the big bet
    # the reach-weighted average of the result matches the read's fold share closely
    avg = (3 * ts + tb) / 4
    assert abs(avg[0] - read[0]) < 0.03

    calls = []

    class Client:
        def _call(self, method, path, body):
            calls.append(body)
            return {}

    rep = apply_locks(Client(), [small, big], lambda *c: read, check=0, relative=True)
    assert rep.locked == 2
    assert calls[1]["mode"]["freqs"][0] > calls[0]["mode"]["freqs"][0]


def test_relative_reads_leave_cells_without_a_read_free():
    from apai.solvers.locking import VillainNode, relative_targets

    nd = VillainNode((), ["check", "bet"], np.array([0.6, 0.4]), ("turn", "caller", "probe"))
    assert relative_targets([nd], lambda *c: None) == {}

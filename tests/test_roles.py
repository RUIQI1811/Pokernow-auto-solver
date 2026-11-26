import numpy as np
import pytest

from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, HandHistory, Street
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.features.roles import RoleCounts, role_actions, role_decision_points, role_table
from apai.modeling.role_profile import estimate, profile

P, F, T, R = Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER


def _hand(players, actions):
    return HandHistory(
        hand_id="h1",
        table_id="t",
        deck_seed=None,
        players=players,
        button=0,
        small_blind=1,
        big_blind=2,
        starting_stacks=[200] * len(players),
        hole_cards={},
        board=[],
        actions=[ActionRecord(st, seat, kind, amt, 0) for st, seat, kind, amt in actions],
        shown={},
    )


def _roles(h):
    return [(r.player, r.street, r.role, r.situation, r.label) for r in role_actions(h)]


def test_limp_iso_then_caller_probes_and_initiative_moves():
    # HU, seat 0 button/SB limps, BB raises (iso), SB calls. Flop checks through; turn: SB bets
    # first (a donk into the preflop raiser), BB calls; river: SB bets again, BB folds.
    h = _hand(
        ["a", "b"],
        [
            (P, 0, K.POST_SB, 1),
            (P, 1, K.POST_BB, 2),
            (P, 0, K.CALL, 1),
            (P, 1, K.RAISE, 6),
            (P, 0, K.CALL, 6),
            (F, 0, K.CHECK, 0),
            (F, 1, K.CHECK, 0),
            (T, 0, K.BET, 8),
            (T, 1, K.CALL, 8),
            (R, 0, K.BET, 20),
            (R, 1, K.FOLD, 0),
        ],
    )
    assert _roles(h) == [
        ("a", "preflop", "preflop", "open", PASSIVE),
        ("b", "preflop", "preflop", "bb_option", AGGRESSIVE),
        ("a", "preflop", "preflop", "vs_open", PASSIVE),
        ("a", "flop", "caller", "donk", PASSIVE),
        ("b", "flop", "aggressor", "no_bet", PASSIVE),
        ("a", "turn", "caller", "donk", AGGRESSIVE),  # preflop caller active postflop
        ("b", "turn", "aggressor", "facing_bet", PASSIVE),  # preflop aggressor passive postflop
        ("a", "river", "caller", "donk", AGGRESSIVE),  # roles stay fixed by preflop, whoever bet the turn
        ("b", "river", "aggressor", "facing_bet", FOLD),
    ]
    turn_bet = role_actions(h)[5]
    assert turn_bet.size == pytest.approx(8 / 16)
    # contexts line up with decision_points, size bucket at index 3
    ctx = [c for _, c, _ in role_decision_points(h)]
    assert ctx[5] == ("turn", "BTN", "caller/donk", 0, "caller")
    assert ctx[6][3] == 1  # facing a half-pot bet: bucket "up to 1/2"


def test_limped_pot_stays_limped():
    # 3-way: button limps, SB completes, BB checks. Nobody raised preflop: every postflop action
    # is in a limped pot, whoever bets.
    h = _hand(
        ["btn", "sb", "bb"],
        [
            (P, 1, K.POST_SB, 1),
            (P, 2, K.POST_BB, 2),
            (P, 0, K.CALL, 2),
            (P, 1, K.CALL, 1),
            (P, 2, K.CHECK, 0),
            (F, 1, K.CHECK, 0),
            (F, 2, K.BET, 3),
            (F, 0, K.CALL, 3),
            (F, 1, K.FOLD, 0),
            (T, 2, K.CHECK, 0),
            (T, 0, K.BET, 6),
            (T, 2, K.FOLD, 0),
        ],
    )
    r = _roles(h)
    assert r[0] == ("btn", "preflop", "preflop", "open", PASSIVE)
    assert r[1] == ("sb", "preflop", "preflop", "vs_limp", PASSIVE)
    assert r[2] == ("bb", "preflop", "preflop", "bb_option", PASSIVE)
    assert r[3] == ("sb", "flop", "limped", "no_bet", PASSIVE)
    assert r[4] == ("bb", "flop", "limped", "no_bet", AGGRESSIVE)
    assert r[5] == ("btn", "flop", "limped", "facing_bet", PASSIVE)
    assert r[7] == ("bb", "turn", "limped", "no_bet", PASSIVE)
    assert r[8] == ("btn", "turn", "limped", "no_bet", AGGRESSIVE)


def test_profile_shrinks_small_cells_and_respects_legal_actions():
    c = RoleCounts([0, 1, 3], [0.5, 0.5, 0.75])
    cell = estimate(c, "no_bet", strength=4)
    assert cell.probs[FOLD] == 0 and cell.intervals[FOLD] == (0.0, 0.0)
    assert cell.probs[AGGRESSIVE] == pytest.approx((2 + 3) / 8)  # flat prior over check / bet
    assert cell.size == 0.5
    big = estimate(RoleCounts([40, 50, 10]), "facing_bet", strength=4)
    assert big.probs[FOLD] == pytest.approx(41.33 / 104, abs=1e-3)
    lo, hi = big.intervals[FOLD]
    assert lo < 0.4 < hi and hi - lo < 0.2

    h = _hand(
        ["a", "b"],
        [(P, 0, K.POST_SB, 1), (P, 1, K.POST_BB, 2), (P, 0, K.RAISE, 5), (P, 1, K.FOLD, 0)],
    )
    prof = profile(role_table([h, h])["b"])
    assert prof["preflop"][("preflop", "vs_open")].n == 2
    assert np.isclose(sum(prof["preflop"][("preflop", "vs_open")].probs), 1)


def test_nonraiser_block_pools_caller_and_limped():
    cells = {
        ("flop", "caller", "donk"): RoleCounts([0, 3, 1]),
        ("flop", "caller", "probe"): RoleCounts([0, 1, 1]),
        ("flop", "limped", "no_bet"): RoleCounts([0, 4, 2]),
        ("flop", "limped", "facing_bet"): RoleCounts([2, 1, 0]),
        ("flop", "aggressor", "no_bet"): RoleCounts([0, 5, 5]),
    }
    prof = profile(cells)
    assert prof["nonraiser"][("postflop", "no_bet")].n == 12
    assert prof["nonraiser"][("postflop", "facing_bet")].n == 3
    assert ("postflop", "no_bet") in prof["aggressor"]

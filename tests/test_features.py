import numpy as np
import pytest

from apai.agents import make_agent
from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, HandHistory, Street
from apai.env import TableConfig
from apai.env.table import Table
from apai.features import hand_events
from apai.modeling import BetaPrior, MixturePrior, fit_beta_binomial, fit_mixture, posterior

P, F = Street.PREFLOP, Street.FLOP


def _hand(players, actions, shown=None):
    return HandHistory(
        hand_id="h1",
        table_id="t",
        deck_seed=None,
        players=players,
        button=0,
        small_blind=1,
        big_blind=2,
        starting_stacks=[200] * len(players),
        hole_cards=dict(shown or {}),
        board=[],
        actions=[ActionRecord(st, seat, kind, 0, 0) for st, seat, kind in actions],
        shown=dict(shown or {}),
    )


def _ev(hist):
    return {(e.player, e.stat): e.hit for e in hand_events(hist)}


def test_three_way_open_three_bet_and_cbet_fold():
    # seats: 0 button, 1 SB, 2 BB. Button opens, SB 3-bets, BB folds, button calls;
    # flop: SB (aggressor) c-bets, button folds.
    h = _hand(
        ["btn", "sb", "bb"],
        [
            (P, 1, K.POST_SB),
            (P, 2, K.POST_BB),
            (P, 0, K.RAISE),
            (P, 1, K.RAISE),
            (P, 2, K.FOLD),
            (P, 0, K.CALL),
            (F, 1, K.BET),
            (F, 0, K.FOLD),
        ],
    )
    ev = _ev(h)
    assert ev[("btn", "open@BTN")] and not ev[("btn", "limp@BTN")]
    assert ev[("btn", "vpip@BTN")] and ev[("btn", "pfr@BTN")]
    assert ev[("sb", "three_bet@SB")] and ev[("sb", "defend@SB")]
    assert ev[("bb", "four_bet@BB")] is False  # BB faced two raises: a 4-bet spot
    assert ("bb", "three_bet@BB") not in ev
    assert ev[("btn", "fold_to_3bet@BTN")] is False and ev[("btn", "four_bet@BTN")] is False
    assert ev[("bb", "vpip@BB")] is False and ev[("bb", "pfr@BB")] is False
    assert ev[("sb", "cbet_flop")] is True
    assert ev[("btn", "fold_to_cbet_flop")] is True
    assert ev[("btn", "afq_flop")] is False and ev[("sb", "afq_flop")] is True
    assert ("sb", "fold_to_cbet_flop") not in ev
    assert ev[("btn", "wtsd")] is False and ev[("sb", "wtsd")] is False  # nobody reached showdown


def test_heads_up_limp_check_and_no_cbet_events():
    # HU: button (seat 0) is the SB and completes, BB checks. No raise, so no 3-bet or c-bet chances.
    h = _hand(
        ["a", "b"],
        [
            (P, 0, K.POST_SB),
            (P, 1, K.POST_BB),
            (P, 0, K.CALL),
            (P, 1, K.CHECK),
            (F, 1, K.BET),
            (F, 0, K.FOLD),
        ],
    )
    ev = _ev(h)
    assert ev[("a", "vpip@BTN")] is True and ev[("a", "pfr@BTN")] is False
    assert ev[("a", "limp@BTN")] is True and ev[("a", "open@BTN")] is False
    assert ev[("b", "iso@BB")] is False  # checked behind the limp
    assert ev[("b", "vpip@BB")] is False  # checking the big blind is not voluntary
    assert not any(stat.startswith(("three_bet", "cbet", "fold_to_cbet")) for _, stat in ev)


def test_raise_over_cbet_check_raise_and_bet_size():
    h = _hand(
        ["a", "b", "c"],
        [
            (P, 1, K.POST_SB),
            (P, 2, K.POST_BB),
            (P, 0, K.RAISE),
            (P, 1, K.CALL),
            (P, 2, K.CALL),
            (F, 1, K.CHECK),
            (F, 2, K.CHECK),
            (F, 0, K.BET),
            (F, 1, K.RAISE),
            (F, 2, K.FOLD),  # c folds to a raise, not to the c-bet
            (F, 0, K.CALL),
        ],
    )
    ev = _ev(h)
    assert ev[("b", "fold_to_cbet_flop")] is False
    assert ("c", "fold_to_cbet_flop") not in ev
    assert ev[("b", "three_bet@SB")] is False and ev[("c", "three_bet@BB")] is False
    assert ev[("b", "check_raise_flop")] is True and ev[("c", "check_raise_flop")] is False


def test_refuses_hidden_hole_cards():
    table = Table(TableConfig(n_players=2, starting_stack=200))
    hist = table.play_hand([make_agent("tag", "a"), make_agent("station", "b")], deck_seed=1, button=0)
    with pytest.raises(ValueError):
        hand_events(hist)
    hand_events(hist.public_view())


def test_beta_binomial_recovers_population_and_shrinks():
    rng = np.random.default_rng(0)
    p = rng.beta(6, 14, size=400)  # mean 0.3, strength 20
    n = rng.integers(50, 300, size=400)
    k = rng.binomial(n, p)
    prior = fit_beta_binomial(k, n)
    assert abs(prior.mean - 0.3) < 0.02
    assert 12 < prior.strength < 32
    mean, lo, hi = posterior(BetaPrior(6, 14), 0, 0)
    assert mean == pytest.approx(0.3) and lo < 0.3 < hi
    mean, _, _ = posterior(BetaPrior(6, 14), 9, 10)  # 9 of 10: pulled toward 0.3
    assert 0.45 < mean < 0.9


def test_mixture_prior_uses_one_stat_to_sharpen_another():
    # two clusters: tight (stat0 0.1, stat1 0.05) and loose (stat0 0.6, stat1 0.4)
    rng = np.random.default_rng(1)
    centers = np.array([[0.1, 0.05], [0.6, 0.4]])
    lab = rng.integers(0, 2, 200)
    p = np.clip(centers[lab] + rng.normal(0, 0.02, (200, 2)), 0.01, 0.99)
    n = np.full((200, 2), 400)
    k = rng.binomial(n, p)
    prior, _ = fit_mixture(k, n, 2, seed=0)
    assert sorted(np.round(prior.weights, 1)) == pytest.approx([0.5, 0.5], abs=0.15)
    # 50 chances of stat0 at 0.6 but no data on stat1: stat1 should be pulled to ~0.4, not the pool mean
    post = prior.posterior(np.array([30, 0]), np.array([50, 0]))
    assert post[1][0] == pytest.approx(0.4, abs=0.05)
    assert post[1][1] < 0.4 < post[1][2]


def test_opponent_model_detects_a_style_change_and_not_noise():
    from apai.modeling import OpponentModel

    prior, _ = fit_mixture(np.array([[10, 50], [40, 20], [12, 48], [38, 22]]), np.full((4, 2), 100), 2)
    rng = np.random.default_rng(3)
    calm = OpponentModel(prior, ["a", "b"], threshold=8.0)
    shift = OpponentModel(prior, ["a", "b"], threshold=8.0)
    for h in range(600):
        calm.add_counts("p", rng.binomial(1, [0.1, 0.5]).astype(float), np.ones(2))
        p = [0.1, 0.5] if h < 300 else [0.4, 0.2]
        shift.add_counts("p", rng.binomial(1, p).astype(float), np.ones(2))
    assert calm.players["p"].changes == []
    assert shift.players["p"].changes and 300 < shift.players["p"].changes[0] <= 400
    prof = shift.profile("p")
    assert abs(prof.stats["a"][0] - 0.4) < 0.1 and prof.hands == 600


def test_capped_prior_lets_own_counts_outweigh_an_overconfident_pool():
    # pool sure a stat sits at 2% (strength 1000); a player who hit 8 of 40
    sure = MixturePrior(np.array([1.0]), np.array([[20.0]]), np.array([[980.0]]))
    capped = sure.capped(20)
    assert capped.a[0, 0] + capped.b[0, 0] == pytest.approx(20)
    assert capped.a[0, 0] / (capped.a[0, 0] + capped.b[0, 0]) == pytest.approx(0.02)
    k, n = np.array([8.0]), np.array([40.0])
    ((m_sure, lo_sure, hi_sure),) = sure.posterior(k, n)
    ((m_cap, lo_cap, hi_cap),) = capped.posterior(k, n)
    assert hi_sure < 0.2 / 4  # the uncapped pool all but ignores the player
    assert lo_cap < 8 / 40 < hi_cap and m_cap > 0.1
    # weak components are left alone
    weak = MixturePrior(np.array([1.0]), np.array([[2.0]]), np.array([[3.0]]))
    assert weak.capped(20).a[0, 0] == 2.0

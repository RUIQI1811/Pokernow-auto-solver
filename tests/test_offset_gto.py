import numpy as np

from apai.agents.offset_gto import ReadTracker, targets_from_counts
from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, HandHistory, Street
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.features.roles import RoleCounts

P, F, T = Street.PREFLOP, Street.FLOP, Street.TURN


def _hand(i):
    # HU: a (button) raises, b calls; flop b checks, a bets, b folds
    acts = [
        (P, 0, K.POST_SB, 1),
        (P, 1, K.POST_BB, 2),
        (P, 0, K.RAISE, 6),
        (P, 1, K.CALL, 6),
        (F, 1, K.CHECK, 0),
        (F, 0, K.BET, 4),
        (F, 1, K.FOLD, 0),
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


def test_tracker_reads_only_after_refresh_and_merges_streets():
    tr = ReadTracker("b", refresh=3, min_chances=2)
    tr.observe(_hand(0))
    tr.observe(_hand(1))
    assert tr.targets() is None and tr.version == 0
    tr.observe(_hand(2))
    assert tr.version == 1
    s = tr.summary()
    assert s["flop/caller/donk"] == [0, 3, 0]
    assert s["flop/caller/facing_bet"] == [3, 0, 0]
    assert s["postflop/caller/facing_bet"] == [3, 0, 0]
    tg = tr.targets()
    # flop facing a bet: folds; the turn has no counts of its own and falls back to all streets
    assert tg("flop", "caller", "facing_bet")[FOLD] > 0.5
    assert np.allclose(tg("turn", "caller", "facing_bet"), tg("flop", "caller", "facing_bet"))
    assert tg("flop", "aggressor", "no_bet") is None  # never saw b as the preflop raiser


def test_targets_need_min_chances():
    cells = {("flop", "caller", "donk"): RoleCounts([0, 5, 1])}
    assert targets_from_counts(cells, min_chances=20)("flop", "caller", "donk") is None
    t = targets_from_counts(cells, min_chances=5)("flop", "caller", "donk")
    assert t[FOLD] == 0 and t[PASSIVE] > t[AGGRESSIVE]


def test_offset_street_falls_back_to_gto_on_solver_error(monkeypatch):
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.agents.offset_gto import OffsetGtoAgent
    from apai.solvers.gtopen import GTOpenClient, GTOpenError

    tr = ReadTracker("b")
    tr._cells = {("postflop", "caller", "facing_bet"): RoleCounts([30, 0, 0])}
    agent = OffsetGtoAgent(GTOpenClient("http://127.0.0.1:9"), tr)

    def boom(self, obs, targets):
        raise GTOpenError("tree too large")

    monkeypatch.setattr(OffsetGtoAgent, "_offset_street", boom)
    monkeypatch.setattr(HeadsUpGtoAgent, "_start_street", lambda self, obs: True)
    assert agent._start_street(type("Obs", (), {"street": Street.FLOP})())
    assert agent.stats["offset_errors"] == 1

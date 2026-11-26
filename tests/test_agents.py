import random

from apai.agents import ARCHETYPES, RuleAgent
from apai.agents.hand_strength import equity, hand_class, preflop_percentile
from apai.core import ActionKind, Street
from apai.env import Table, TableConfig


def test_hand_class_and_percentiles():
    assert hand_class("Ah", "Kh") == "AKs"
    assert hand_class("9c", "Ad") == "A9o"
    assert hand_class("Td", "Tc") == "TT"
    assert preflop_percentile("As", "Ad") < preflop_percentile("Ks", "Kd") < preflop_percentile("7c", "2d")
    assert preflop_percentile("7c", "2d") > 0.95


def test_equity_sane():
    rng = random.Random(0)
    assert 0.80 < equity(("Ah", "Ad"), (), 1, 3000, rng) < 0.90
    assert equity(("Ah", "Ad"), (), 5, 3000, rng) < equity(("Ah", "Ad"), (), 1, 3000, rng)
    assert equity(("Ah", "Kh"), ("Qh", "Jh", "Th"), 3, 300, rng) == 1.0  # royal flush


def _vpip(histories, seat_name):
    played = vol = 0
    for h in histories:
        seat = h.players.index(seat_name)
        played += 1
        if any(
            a.seat == seat and a.street is Street.PREFLOP and a.kind in (ActionKind.CALL, ActionKind.RAISE)
            for a in h.actions
        ):
            vol += 1
    return vol / played


def test_archetypes_play_legally_with_deep_uneven_stacks_and_differ():
    names = ["nit", "tag", "lag", "station", "maniac", "passive"]
    agents = [RuleAgent(n, seed=i, samples=60) for i, n in enumerate(names)]
    rng = random.Random(7)
    table = Table(
        TableConfig(
            n_players=6, stack_mode="persistent", starting_stacks=[rng.randint(200, 1000) for _ in range(6)]
        )
    )
    hists = [table.play_hand(agents, deck_seed=k) for k in range(300)]  # strict: raises on any illegal move
    vpip = {n: _vpip(hists, n) for n in names}
    assert vpip["nit"] < vpip["tag"] < vpip["lag"] < vpip["maniac"]
    assert vpip["station"] > vpip["tag"]
    assert vpip["passive"] < vpip["lag"]


def test_all_archetypes_registered():
    assert {"nit", "tag", "lag", "station", "maniac", "passive"} <= set(ARCHETYPES)


def test_v2_archetypes_widen_heads_up_and_fold_to_bets():
    from apai.agents.rule_based import ARCHETYPES

    old, new = ARCHETYPES["tag"], ARCHETYPES["tag_v2"]
    assert old.preflop("open_raise", 2) == old.open_raise  # original bots unchanged
    assert new.preflop("open_raise", 6) == new.open_raise
    assert new.preflop("open_raise", 9) == new.open_raise
    assert 0.5 < new.preflop("open_raise", 2) < 0.7
    assert {f"{n}_v2" for n in ["nit", "tag", "lag", "station", "maniac", "passive"]} <= set(ARCHETYPES)

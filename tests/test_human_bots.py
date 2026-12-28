import random

import pytest

from apai.agents import make_agent
from apai.agents.human_like import HumanAgent, human_styles
from apai.core.types import ActionKind, Street
from apai.data.phh import read_hands
from apai.env import Table, TableConfig
from apai.modeling.human_style import StyleTally

HAND = """[1]
variant = 'NT'
ante_trimming_status = false
antes = [0, 0]
blinds_or_straddles = [0.25, 0.50]
min_bet = 0.50
starting_stacks = [50.00, 61.37]
actions = ['d dh p1 ????', 'd dh p2 ????', 'p2 cbr 1.50', 'p1 cc', 'd db 5h2s8h', 'p1 cc', 'p2 cbr 2', 'p1 cbr 48.50', 'p2 cc', 'd db Ad', 'd db 2c', 'p1 sm 5s5d', 'p2 sm AhKh']
players = ['big', 'button']
"""
STYLES = ("nit", "tag", "lag", "station", "maniac", "passive")


def test_phh_heads_up_hand():
    (h,) = read_hands(HAND.splitlines())
    assert h.players[h.button] == "button" and (h.small_blind, h.big_blind) == (25, 50)
    assert [a.kind for a in h.actions[:4]] == [
        ActionKind.POST_SB,
        ActionKind.POST_BB,
        ActionKind.RAISE,
        ActionKind.CALL,
    ]
    check, bet, jam, call = h.actions[4:]
    assert (check.kind, bet.kind, jam.kind, call.kind) == (
        ActionKind.CHECK,
        ActionKind.BET,
        ActionKind.RAISE,
        ActionKind.CALL,
    )
    assert jam.street is Street.FLOP and jam.all_in and not call.all_in and call.amount == 4650
    assert h.board == ["5h", "2s", "8h", "Ad", "2c"] and h.shown[0] == ("5s", "5d")


def test_phh_leaves_out_other_games_and_shares_the_file():
    ring = HAND.replace("[0.25, 0.50]", "[0.25, 0.50, 0]")
    unknown = HAND.replace("61.37", "inf")
    assert not list(read_hands((ring + unknown).splitlines()))
    text = (HAND * 5).splitlines()
    assert [len(list(read_hands(text, 2, k, 2))) for k in (0, 1)] == [3, 2]


def test_tally_of_one_hand():
    (h,) = read_hands(HAND.splitlines())
    t = StyleTally()
    t.observe(h, 0, random.Random(0))
    assert t.spots["preflop|preflop|vs_open"] == [0, 1, 0]
    assert t.spots["flop|caller|facing_bet"] == [0, 0, 1]
    assert t.faced["flop|facing_bet"][2] == [0, 0, 1]  # 2 into 3 is 0.67 pot
    assert t.jams["flop|raise"][-1] == [1, 1] and t.ends == [1, 1]
    assert sum(t.shown["flop|raise"]) == 1
    both = StyleTally()
    both.merge(t)
    both.merge(t)
    assert both.hands == 2 and both.spots["flop|caller|facing_bet"] == [0, 0, 2]


def _tally(style: str, hands: int) -> StyleTally:
    me, opp = make_agent(style, name="me", seed=1), make_agent("tag_v3", name="opp", seed=2)
    table, tally, rng = Table(TableConfig(n_players=2)), StyleTally(), random.Random(0)
    for k in range(hands):
        tally.observe(table.play_hand([me, opp], deck_seed=k), 0, rng, strength=False)
    return tally


def test_v3_bots_play_legally_at_any_depth():
    rng = random.Random(3)
    for k, style in enumerate(STYLES):
        agents = [make_agent(f"{style}_v3", seed=k), make_agent("maniac_v3", name="other", seed=k + 9)]
        stacks = [rng.randint(20, 1000), rng.randint(20, 1000)]
        table = Table(TableConfig(n_players=2, stack_mode="persistent", starting_stacks=stacks))
        for d in range(60):
            table.play_hand(agents, deck_seed=100 * k + d)  # strict: raises on any illegal move


def test_v3_bots_fold_to_raises_and_differ():
    nit, station = _tally("nit_v3", 1500), _tally("station_v3", 1500)

    def fold(t: StyleTally, situation: str) -> float:
        rows = [c for k, c in t.spots.items() if k.endswith(situation) and not k.startswith("preflop")]
        return sum(c[0] for c in rows) / sum(map(sum, rows))

    assert fold(nit, "facing_bet") > fold(station, "facing_bet") + 0.05
    assert fold(nit, "facing_raise") > 0.2  # the _v2 bots hardly ever do


def test_v3_bots_play_legally_at_every_table_size():
    rng = random.Random(5)
    for n in range(3, 10):
        agents = [make_agent(f"{STYLES[k % 6]}_v3", name=str(k), seed=k) for k in range(n)]
        stacks = [rng.randint(20, 1000) for _ in range(n)]
        table = Table(TableConfig(n_players=n, stack_mode="persistent", starting_stacks=stacks))
        for d in range(25):
            table.play_hand(agents, deck_seed=100 * n + d)


def test_v3_bots_fold_more_to_a_bet_with_two_opponents_left():
    ring = human_styles()["tag_v3"]["ring"]["cells"]
    for role in ("aggressor", "caller"):
        two, one = ring[f"flop+|{role}|facing_bet|2"], ring[f"flop|{role}|facing_bet|2"]
        assert two[0] > one[0]


def test_single_players_are_heads_up_only_and_bots_take_odd_sizes():
    three = Table(TableConfig(n_players=3))
    with pytest.raises(ValueError, match="heads-up"):
        three.play_hand([make_agent("p01_v3", name=str(i)) for i in range(3)], deck_seed=1)
    odd = HumanAgent("maniac_v3", seed=4)
    odd.bet_sizes = [0.08]
    table = Table(TableConfig(n_players=2, starting_stack=1000))
    hists = [table.play_hand([odd, make_agent("caller")], deck_seed=k) for k in range(80)]
    first = [a.amount for h in hists for a in h.actions if a.kind is ActionKind.BET and a.seat == 0]
    assert first and max(first) <= 100


def test_styles_file_has_no_names():
    assert {f"{s}_v3" for s in STYLES} <= set(human_styles())
    fields = {"cells", "bluff", "slow", "bluff_share", "sizes", "jams"}
    for name, p in human_styles().items():
        ring = name.removesuffix("_v3") in STYLES
        assert set(p) == (fields | {"ring"} if ring else fields)
        assert not ring or set(p["ring"]) == fields

import dataclasses
import random

import pytest

from apai.agents import CallingAgent, RandomAgent
from apai.core import Action, ActionKind, Observation, Street
from apai.env import IllegalActionError, Table, TableConfig


class Shover:
    def __init__(self, name):
        self.name = name

    def act(self, obs):
        if obs.legal.max_raise_to is not None:
            return Action.raise_to(obs.legal.max_raise_to)
        return Action.call()


class Spy:
    """Random play, but keeps every observation it receives."""

    def __init__(self, name, seed):
        self.name = name
        self.inner = RandomAgent(name, seed=seed)
        self.seen: list[Observation] = []

    def act(self, obs):
        self.seen.append(obs)
        return self.inner.act(obs)


@pytest.mark.parametrize("n", [2, 6, 9])
def test_chips_conserved_with_uneven_deep_stacks(n):
    rng = random.Random(n)
    stacks = [rng.randint(200, 1000) for _ in range(n)]  # 1/2 blinds, 100-500bb deep
    table = Table(TableConfig(n_players=n, stack_mode="persistent", starting_stacks=stacks))
    agents = [RandomAgent(f"r{i}", seed=i) for i in range(n)]
    for k in range(400):
        h = table.play_hand(agents, deck_seed=k)
        assert sum(h.payoffs) == 0
        assert all(s >= 0 for s in table.stacks)
        assert sum(table.stacks) == sum(h.starting_stacks)
        assert all(a.amount >= 0 for a in h.actions)
        assert all(a.amount == 0 for a in h.actions if a.kind in (ActionKind.CHECK, ActionKind.FOLD))


def test_heads_up_button_posts_small_blind_and_acts_last_postflop():
    table = Table(TableConfig(n_players=2))
    h = table.play_hand([CallingAgent("a"), CallingAgent("b")], deck_seed=3, button=0)
    sb = [a for a in h.actions if a.kind is ActionKind.POST_SB][0]
    bb = [a for a in h.actions if a.kind is ActionKind.POST_BB][0]
    assert sb.seat == 0 and bb.seat == 1  # button (seat 0) is the small blind
    first_pre = [
        a
        for a in h.actions
        if a.street is Street.PREFLOP and a.kind not in (ActionKind.POST_SB, ActionKind.POST_BB)
    ][0]
    first_flop = [a for a in h.actions if a.street is Street.FLOP][0]
    assert first_pre.seat == 0  # button acts first preflop
    assert first_flop.seat == 1  # and last postflop


def test_six_max_order_and_blinds_follow_button():
    table = Table(TableConfig(n_players=6))
    h = table.play_hand([CallingAgent(f"c{i}") for i in range(6)], deck_seed=1, button=3)
    posts = [a for a in h.actions if a.kind in (ActionKind.POST_SB, ActionKind.POST_BB)]
    assert [(p.seat, p.amount) for p in posts] == [(4, 1), (5, 2)]
    first = [a for a in h.actions if a.kind is ActionKind.CALL][0]
    assert first.seat == 0  # UTG is left of the big blind
    assert table.button == 4  # button moves one seat


def test_same_seed_same_hand():
    def play():
        t = Table(TableConfig(n_players=6, table_id="t"))
        return t.play_hand([RandomAgent(f"r{i}", seed=i) for i in range(6)], deck_seed=42, button=2)

    a, b = play(), play()
    assert a.hole_cards == b.hole_cards and a.board == b.board
    assert a.actions == b.actions and a.payoffs == b.payoffs


def test_side_pots_three_way_all_in():
    # seats: 0 = button (200), 1 = small blind (50), 2 = big blind (100)
    # dealing goes SB, BB, BTN twice: SB gets AA, BB gets KK, button QQ
    deck = "As Ks Qs Ac Kc Qc 2c 3d 7h 8d 2d Jc 2h 4s".split()
    table = Table(TableConfig(n_players=3, stack_mode="persistent", starting_stacks=[200, 50, 100]))
    h = table.play_hand([Shover("btn"), Shover("sb"), Shover("bb")], button=0, deck=deck)
    assert h.board == ["3d", "7h", "8d", "Jc", "4s"]
    # main pot 150 -> SB; side pot 100 (BB and button) -> BB; button's extra 100 is returned
    assert h.payoffs == [-100, 100, 0]
    assert set(h.shown) == {0, 1, 2}
    assert table.stacks == [100, 150, 100]


def test_observation_holds_no_hidden_cards():
    agents = [Spy(f"s{i}", seed=i) for i in range(6)]
    table = Table(TableConfig(n_players=6))
    field_names = {f.name for f in dataclasses.fields(Observation)}
    assert field_names == {
        "hand_id",
        "seat",
        "hole_cards",
        "board",
        "street",
        "pot",
        "players",
        "button",
        "small_blind",
        "big_blind",
        "actions",
        "legal",
    }
    for k in range(60):
        h = table.play_hand(agents, deck_seed=k)
        for agent in agents:
            for obs in agent.seen:
                if obs.hand_id != h.hand_id:
                    continue
                assert obs.hole_cards == h.hole_cards[obs.seat]
                assert list(obs.board) == h.board[: len(obs.board)]
                assert obs.street is Street.from_index([0, 3, 4, 5].index(len(obs.board)))


def test_public_view_drops_unshown_cards():
    table = Table(TableConfig(n_players=6))
    for k in range(30):
        h = table.play_hand([RandomAgent(f"r{i}", seed=i) for i in range(6)], deck_seed=k)
        pub = h.public_view()
        assert set(pub.hole_cards) == set(h.shown)
        assert pub.deck_seed is None
        for seat, cards in pub.hole_cards.items():
            assert cards == h.hole_cards[seat]


def test_illegal_action_strict_and_lenient():
    class CheckAlways:
        def __init__(self, name):
            self.name = name

        def act(self, obs):
            return Action.check()

    with pytest.raises(IllegalActionError):
        Table(TableConfig(n_players=2)).play_hand([CheckAlways("a"), CheckAlways("b")], deck_seed=1)
    h = Table(TableConfig(n_players=2, strict=False)).play_hand(
        [CheckAlways("a"), CheckAlways("b")], deck_seed=1
    )
    assert h.actions[2].kind is ActionKind.FOLD  # button faced the big blind and was folded


def test_raise_amount_out_of_range_is_clamped_when_lenient():
    class Huge:
        def __init__(self, name):
            self.name = name

        def act(self, obs):
            if obs.legal.min_raise_to is not None:
                return Action.raise_to(10**9)
            return Action.call()

    h = Table(TableConfig(n_players=2, strict=False)).play_hand([Huge("a"), Huge("b")], deck_seed=1)
    assert any(a.all_in for a in h.actions)
    with pytest.raises(IllegalActionError):
        Table(TableConfig(n_players=2)).play_hand([Huge("a"), Huge("b")], deck_seed=1)

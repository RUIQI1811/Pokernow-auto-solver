"""The trained read of the opponent (docs/phase13-trained-read.md)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from apai.agents import make_agent
from apai.agents.trained_gto import PlayerRead, TrainedGtoAgent, blend, line_of, on_tree, range_text
from apai.core.types import Action, ActionKind, ActionRecord, HandHistory, Street
from apai.env.table import Table, TableConfig
from apai.eval.card_tables import CARD_INDEX, HAS_CARD, combo
from apai.modeling.line_state import (
    ALL_IN,
    FOLD,
    N_ACTIONS,
    N_HAND,
    N_PUBLIC,
    PASSIVE,
    LineState,
    board_strength,
    walk,
)
from apai.modeling.preflop_stats import PreflopRates
from apai.modeling.trained_read import Belief, TrainedRead, seen_hand

BOARD = ("Ks", "7h", "2d", "9d", "4c")


class Watch:
    def __init__(self, agent, seen):
        self.name, self.agent, self.seen = agent.name, agent, seen

    def act(self, obs):
        self.seen.append(obs)
        return self.agent.act(obs)


@pytest.fixture(scope="module")
def played():
    """Hands of two bots, with what each saw at every decision."""
    bots = [make_agent(n, name=n, seed=1) for n in ("lag_v3", "station_v3")]
    out = []
    for i in range(60):
        seen = []
        table = Table(TableConfig(n_players=2, starting_stack=200))
        hist = table.play_hand([Watch(b, seen) for b in bots], deck_seed=i, button=i % 2)
        out.append((hist, seen))
    return out


@pytest.fixture(scope="module")
def model():
    return TrainedRead.load()


def test_a_finished_hand_and_a_running_one_look_the_same(played):
    for hist, seen in played:
        whole = list(walk(hist))
        assert len(whole) == len(seen)
        for k, obs in enumerate(seen):
            state, line = line_of(obs)
            assert state.actor == obs.seat and np.allclose(state.features(), whole[k][0].features())
            assert [a for _, a in line] == [a for _, a in whole[:k]]
            assert state.to_call == obs.legal.call_amount and state.pot == obs.pot
            assert state.legal()[whole[k][1]]


def test_hands_that_differ_by_suit_names_only_are_equal():
    # nothing on Ks 8s 2s tells clubs, diamonds and hearts apart
    now = board_strength(("Ks", "8s", "2s"))
    assert np.allclose(now[combo(("Ac", "Qd"))], now[combo(("Ah", "Qc"))], atol=1e-6)
    assert board_strength(BOARD)[combo(("Kd", "Kc")), 0] > 0.99


def test_the_model_knows_poker(model):
    """River, pot 20: worse hands fold more, bigger bets are folded to more, and good hands do not fold."""
    state = LineState(0, 1, 2, 200)
    state = state.play(ActionKind.RAISE, 5).play(ActionKind.CALL).deal(BOARD[:3])
    state = state.play(ActionKind.CHECK).play(ActionKind.BET, 10).play(ActionKind.CALL).deal(BOARD[:4])
    state = state.play(ActionKind.CHECK).play(ActionKind.CHECK).deal(BOARD).play(ActionKind.CHECK)
    average = np.zeros(model.dim)
    fold = [model.chances(state.play(ActionKind.BET, 10 + x), average)[:, FOLD] for x in (6, 15, 30)]
    king, seven, air = (combo(c) for c in (("Kh", "Qc"), ("7c", "6c"), ("Jh", "Th")))
    for f in fold:
        assert f[king] < f[seven] < f[air]
        assert f[combo(("Kh", "Kd"))] < 0.05
    live = ~HAS_CARD[_cards(BOARD)].any(axis=0)
    assert fold[0][live].mean() < fold[1][live].mean() < fold[2][live].mean()
    assert np.allclose(model.chances(state, average).sum(axis=1), 1)
    assert (model.chances(state, average)[:, FOLD] == 0).all()  # nothing to fold to


def _cards(board):
    return [CARD_INDEX[c] for c in board]


def small_model(dim=3, hidden=8):
    rng = np.random.default_rng(3)
    shapes = {"a": (hidden, N_PUBLIC + dim), "b": (hidden, N_HAND), "g": (hidden, N_PUBLIC + dim)}
    shapes |= {"c": (hidden, hidden), "d": (N_ACTIONS, hidden)}
    w = {f"{k}.weight": rng.normal(0, 0.4, s) for k, s in shapes.items()}
    return TrainedRead(w | {f"{k}.bias": rng.normal(0, 0.4, s[0]) for k, s in shapes.items() if k != "b"})


def test_the_gradient_used_for_fitting_is_right(played):
    model = small_model()
    seen = [seen_hand(h.public_view(), 0, np.random.default_rng(0)) for h, _ in played]
    seen = [s for s in seen if s is not None]
    assert any(s.shown for s in seen) and not all(s.shown for s in seen)
    surprise = model._surprise(seen)
    z = np.array([0.3, -0.5, 0.8])
    grad = surprise(z)[1]
    for k, d in enumerate(np.eye(3) * 0.05):
        slope = (surprise(z + d)[0] - surprise(z - d)[0]) / 0.1
        assert slope == pytest.approx(grad[k], rel=0.03, abs=0.05)


def test_taking_in_hands_in_two_steps_is_like_taking_them_in_at_once(model, played):
    seen = [seen_hand(h.public_view(), 1, np.random.default_rng(0)) for h, _ in played]
    seen = [s for s in seen if s is not None]
    whole, first = model.fit(seen), model.fit(seen[:30])
    both = model.fit(seen[30:], first)
    start = Belief.start(model.dim)
    assert np.linalg.norm(both.z - whole.z) < 0.35 * np.linalg.norm(whole.z)
    surprise = model._surprise(seen)
    assert surprise(both.z)[0] < surprise(start.z)[0]
    assert np.linalg.eigvalsh(both.precision).min() >= 1 - 1e-6


def defends(answer):
    """The big blind "him" answers a raise."""
    acts = [
        (0, "post_sb", 1, 1),
        (1, "post_bb", 2, 2),
        (0, "raise", 5, 6),
        (1, answer, 4 * (answer == "call"), 6),
    ]
    return HandHistory(
        "h", "t", None, ["me", "him"], 0, 1, 2, [200, 200], {}, [],
        [ActionRecord(Street.PREFLOP, s, ActionKind(k), n, to) for s, k, n, to in acts], {},
    )  # fmt: skip


def test_the_read_moves_toward_the_player_and_survives_a_restart(model):
    state = LineState(0, 1, 2, 200).play(ActionKind.RAISE, 6)
    folds = {}
    for answer in ("fold", "call"):
        read = PlayerRead("him", model)
        folds["average"] = model.chances(state, read.z)[:, FOLD].mean()
        for _ in range(50):
            read.observe(defends(answer))
        folds[answer] = model.chances(state, read.z)[:, FOLD].mean()
    assert folds["call"] < folds["average"] - 0.1 and folds["fold"] > folds["average"] + 0.1
    again = PlayerRead("him", model)
    again.restore(read.state())
    assert np.allclose(again.z, read.z) and (again.hands, again.version) == (50, 2)


class PlaysTheStart:
    """Plays what a model expects of a player nobody knows: GTO, for the model that starts there."""

    def __init__(self, model, name):
        self.model, self.name, self.rng = model, name, np.random.default_rng(3)

    def act(self, obs):
        state = line_of(obs)[0]
        p = self.model.chances(state, self.model.start.z)[combo(obs.hole_cards)]
        k, legal = self.rng.choice(N_ACTIONS, p=p), obs.legal
        if k == FOLD:
            return Action.fold()
        if k == PASSIVE or legal.min_raise_to is None:
            return Action.check() if legal.can_check else Action.call()
        to = round(max(p.street_bet for p in obs.players) + (state.pot + state.to_call) * 0.7)
        to = legal.max_raise_to if k == ALL_IN else max(legal.min_raise_to, min(to, legal.max_raise_to))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)


def read_after(opponent, hands, read=None, start=0):
    """The read of an opponent, and the agent that uses it, after hands against a person-like bot."""
    read = read or PlayerRead(opponent.name, TrainedRead.starting_at("gto"))
    other = make_agent("tag_v3", name="other", seed=1)
    for i in range(start, start + hands):
        table = Table(TableConfig(n_players=2, starting_stack=200))
        read.observe(table.play_hand([opponent, other], deck_seed=i, button=i % 2))
    return read, TrainedGtoAgent(None, read, trust=0.75)


def test_an_unknown_player_and_a_gto_player_get_plain_gto():
    gto = TrainedRead.starting_at("gto")
    read, agent = read_after(PlaysTheStart(gto, "him"), 0)
    assert not read.z.any() and (agent.trust, agent.range_trust) == (0, 0)
    read, agent = read_after(PlaysTheStart(gto, "him"), 100, read)
    assert read.hands == 100 and (agent.trust, agent.range_trust) == (0, 0)


def test_trust_comes_from_his_own_hands_and_survives_a_restart():
    read, agent = read_after(make_agent("station_v3", name="him", seed=1), 200)
    assert agent.trust > 0.5 and agent.range_trust > 0.5
    again = PlayerRead("him", read.model)
    again.restore(json.loads(json.dumps(read.state())))
    assert again.proof == pytest.approx(read.proof) and np.allclose(again.z, read.z)


def test_vpip_and_pfr_tell_his_range_before_the_first_hand():
    model = TrainedRead.starting_at("gto")
    rates = PreflopRates(model)
    agent = TrainedGtoAgent(None, PlayerRead("him", model), 0.75)
    assert agent.read.tell(vpip=0.45, pfr=0.10, hands=200)
    nothing, _, raises = rates(agent.read.z)
    assert (1 - nothing, raises) == pytest.approx((0.45, 0.10), abs=0.04)
    assert agent.range_trust > 0.7 and agent.trust == 0  # nothing is known of his play after the flop

    nothing, _, raises = rates(np.zeros(model.dim))
    agent = TrainedGtoAgent(None, PlayerRead("gto", model), 0.75)
    assert agent.read.tell(1 - nothing, raises, 200)
    assert agent.range_trust == agent.trust == 0  # the numbers of a GTO player


def test_vpip_and_pfr_come_too_late_once_his_hands_are_read(model):
    read, _ = read_after(make_agent("station_v3", name="him", seed=1), 5)
    z = read.z
    assert not read.tell(0.45, 0.10, 200) and (read.z == z).all()
    assert not PlayerRead("him", model).tell(0.45, 0.10, 200)  # this read starts at the average person
    with pytest.raises(ValueError, match="not possible"):
        PlayerRead("him", TrainedRead.starting_at("gto")).tell(0.10, 0.45, 200)


def test_with_a_half_life_old_hands_fade(model):
    start = Belief.start(2)
    known = Belief(np.array([1.0, -2.0]), np.diag([5.0, 9.0]))
    assert np.allclose(known.fade(start, 1.0).z, known.z)
    assert np.allclose(known.fade(start, 0.0).z, 0) and np.allclose(
        known.fade(start, 0.0).precision, np.eye(2)
    )
    reads = [PlayerRead("him", model, half) for half in (None, 25)]
    for answer in ("fold", "call"):
        for read in reads:
            for _ in range(50):
                read.observe(defends(answer))
    state = LineState(0, 1, 2, 200).play(ActionKind.RAISE, 6)
    slow, fast = (model.chances(state, r.z)[:, FOLD].mean() for r in reads)
    assert fast < slow  # he calls now


def test_the_read_never_sees_cards_that_were_not_shown(model, played):
    """Swapping the hidden cards of a hand that ended without a showdown changes nothing."""
    hist = next(h for h, _ in played if not h.shown)
    a = seen_hand(hist, 0, np.random.default_rng(0))
    hist = hist.public_view()
    b = seen_hand(hist, 0, np.random.default_rng(0))
    assert np.array_equal(a.hands, b.hands) and not a.shown


def test_sizes_of_the_read_land_on_the_nearest_size_of_the_tree():
    chances = np.zeros((1, N_ACTIONS))
    chances[0, [PASSIVE, 2, 5, 7, ALL_IN]] = (
        0.4,
        0.1,
        0.2,
        0.2,
        0.1,
    )  # under 0.4 pot, 0.85-1.3, over 2.2, all-in
    sizes = [None, 0.33, 1.0, 9.0]
    assert np.allclose(on_tree(chances, ["check", "bet", "bet", "bet"], sizes, 3), [[0.4, 0.1, 0.4, 0.1]])
    assert np.allclose(on_tree(chances, ["check"], [None], None), [[1.0]])


def test_the_range_is_a_mix_of_the_read_and_the_solver():
    read = np.zeros(1326)
    read[[combo(("Ah", "Ad")), combo(("Kd", "Kc"))]] = 0.2  # as likely as each other
    mixed = blend("AA:0.5,QdJd:1", read, 0.5, BOARD)
    assert mixed.sum() == pytest.approx(1)
    assert mixed[combo(("Kd", "Kc"))] == pytest.approx(0.25)
    assert mixed[combo(("Qd", "Jd"))] == pytest.approx(0.5 * 1 / 4)
    assert mixed[combo(("Ks", "Kc"))] == 0
    assert "KdKc:1" in range_text(read).replace("KcKd", "KdKc")


def test_every_decision_of_his_is_locked_hand_by_hand(model):
    from apai.solvers.gtopen import GTOpenServer, find_binary

    if find_binary() is None:
        pytest.skip("gto-server not built")
    pre = [(0, "post_sb", 1, 1), (1, "post_bb", 2, 2), (0, "raise", 4, 5), (1, "call", 3, 5)]
    acts = [ActionRecord(Street.PREFLOP, s, ActionKind(k), n, to) for s, k, n, to in pre]
    acts += [ActionRecord(st, s, ActionKind.CHECK, 0, 0) for st in (Street.FLOP, Street.TURN) for s in (1, 0)]
    players = [SimpleNamespace(stack=195, street_bet=0, seat=i, name=n) for i, n in enumerate(("me", "him"))]
    obs = SimpleNamespace(
        seat=0, button=0, small_blind=1, big_blind=2, board=BOARD, street=Street.RIVER, actions=tuple(acts),
        pot=10, players=players,
    )  # fmt: skip
    everything = range_text(~HAS_CARD[_cards(BOARD)].any(axis=0) * 1.0)
    with GTOpenServer() as client:
        read = PlayerRead("him", model)
        agent = TrainedGtoAgent(client, read, trust=1.0, iterations={Street.RIVER: 50})
        agent._street_ranges = lambda _: (everything, everything)
        assert agent._read_street(obs)
        node = agent._solve.node(())
        assert node["player"] == 0  # the big blind: him
        state = line_of(obs)[0]
        want = model.chances(state, read.z)
        for hand in node["players"][0]["hands"][::97]:
            i = combo((hand["combo"][:2], hand["combo"][2:]))
            assert hand["strategy"][0] == pytest.approx(want[i, PASSIVE], abs=0.01)
        assert agent.stats["read_locked_nodes"] >= 4

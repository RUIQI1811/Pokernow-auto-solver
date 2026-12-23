import random

import numpy as np
import pytest

from apai.agents.hand_strength import FULL_DECK, evaluate_cards
from apai.agents.offset_gto import ReadTracker
from apai.agents.ring_gto import RingGtoAgent, RingOffsetGtoAgent, _HandOff
from apai.core.types import ActionKind, ActionRecord, LegalActions, Observation, PlayerView, Street
from apai.features.roles import RoleCounts
from apai.solvers.gtopen import GTOpenClient, PreflopGame
from apai.solvers.multiway import (
    STYLES,
    MultiShape,
    MultiwaySolve,
    SeatRead,
    _round_endings,
    _split,
    build_tree,
    continuation_policy,
    fit_shares,
    styled,
    top_share,
    translate,
)
from apai.solvers.preflop import LazyPreflop

EVERY = [(a + b, 1.0) for i, a in enumerate(FULL_DECK) for b in FULL_DECK[i + 1 :]]


def some_range(n, seed):
    return random.Random(seed).sample(EVERY, n)


def test_tree_ends_after_one_raise_and_keeps_chips():
    nodes = build_tree(3, 30, 190, MultiShape(bets=(50.0,)))
    root = nodes[0]
    assert root.player == 0 and root.actions == [("check", 0.0), ("bet", 15.0)]
    vs_bet = nodes[root.children[1]]
    assert vs_bet.player == 1
    # raise pot: call 15 (pot 60), then 60 more
    assert vs_bet.actions == [("fold", 0.0), ("call", 15.0), ("raise", 75.0)]
    vs_raise = nodes[vs_bet.children[2]]
    assert vs_raise.player == 2 and [k for k, _ in vs_raise.actions] == ["fold", "call"]
    for nd in nodes:
        if nd.kind == "leaf":  # everybody still in has paid the same
            assert len({p for p, a in zip(nd.put, nd.live, strict=True) if a}) == 1 and sum(nd.live) >= 2
        if nd.kind == "fold":
            assert sum(nd.live) == 1


def test_tree_offers_all_in_when_stacks_are_short():
    root = build_tree(3, 100, 120, MultiShape())[0]
    assert root.actions[-1] == ("bet", 120)
    assert build_tree(3, 10, 200, MultiShape())[0].actions[-1] == ("bet", 7.5)


def test_continuation_styles_shift_the_baseline():
    s = np.linspace(0.01, 0.99, 50)
    p_bet, p_call = continuation_policy(s, 2, 0.75)
    b, c = styled(p_bet, p_call, STYLES)
    k = {name: i for i, name in enumerate(STYLES)}
    assert (c[k["fold"]] <= p_call).all() and (c[k["call"]] >= p_call).all()
    assert (b[k["raise"]] >= p_bet).all() and (b[k["call"]] <= p_bet).all()
    # one player's odds move by the factor 5
    odds = lambda p: p / (1 - p)  # noqa: E731
    np.testing.assert_allclose(odds(c[k["call"]]), 5 * odds(p_call), rtol=1e-6)
    # fewer bets and calls each against more players
    assert continuation_policy(s, 1, 0.75)[0].mean() > p_bet.mean()
    assert continuation_policy(s, 1, 0.75)[1].mean() > p_call.mean()


def test_round_endings_cover_the_one_bet_round_once():
    # probabilities of all the endings add to one for any bet / call frequencies
    bet, call = [0.3, 0.6, 0.2], [0.5, 0.1, 0.9]
    total = 0.0
    for parts in _round_endings(3):
        p = 1.0
        for b, c, part in zip(bet, call, parts, strict=True):
            p *= [1 - b, b, (1 - b) * (1 - c), (1 - b) * c, 1 - c, c][part]
        total += p
    assert total == pytest.approx(1.0)
    assert len(_round_endings(3)) == 13 and len(_round_endings(2)) == 5


def test_split_shares_a_tied_pot():
    # chances to beat / tie each opponent; with every other result the pot is lost
    beat, tie = [0.5, 0.3, 0.2], [0.2, 0.4, 0.1]
    assert _split(beat[:1], tie[:1]) == pytest.approx(0.5 + 0.2 / 2)
    two = 0.5 * 0.3 + (0.5 * 0.4 + 0.2 * 0.3) / 2 + 0.2 * 0.4 / 3
    assert _split(beat[:2], tie[:2]) == pytest.approx(two)
    assert _split(beat, [*tie[:2], 0.0]) == pytest.approx(two * 0.2)  # the general sum


@pytest.mark.parametrize("board", [["Qs", "8h", "3d"], ["Qs", "8h", "3d", "5c", "Jh"]])
def test_values_share_out_the_pot(board, monkeypatch):
    """Whatever anyone plays, the three players' winnings add to the pot (up to the
    independent-hands approximation)."""
    # every player's value is for his own play without the tremble the others see
    monkeypatch.setattr("apai.solvers.multiway.TREMBLE", 0.0)
    ranges = [some_range(150, k) for k in range(3)]
    m = MultiwaySolve(board, ranges, 30, 190, iterations=2, runouts=30, batch=30)
    total = 0.0
    for p, (v, w) in enumerate(zip(m.root_values, m.weights, strict=True)):
        others = np.prod([x.sum() for j, x in enumerate(m.weights) if j != p])
        total += float((v * w).sum() / (w.sum() * others))
    # hands sharing a card are removed for each pair of players: about 8% per opponent
    assert total == pytest.approx(30 * 0.92**2, rel=0.05)


def test_river_solve_plays_the_nuts_and_folds_air():
    board = ["Qs", "8h", "3d", "5c", "Jh"]
    ranges = [some_range(200, 1) + [("Th9h", 1.0), ("4c2d", 1.0)]] * 3
    m = MultiwaySolve(board, ranges, 30, 190, iterations=150)
    facing = (2,)  # first player bets 3/4 pot
    kinds = [k for k, _ in m.node(facing).actions]
    nuts = m.strategy(facing, ("9h", "Th"))
    air = m.strategy(facing, ("4c", "2d"))
    assert nuts[kinds.index("fold")] < 0.02 and nuts[kinds.index("raise")] > 0.5
    assert air[kinds.index("fold")] > 0.7
    assert m.strategy(facing, ("Qs", "2d")) is None  # not a hand he can hold


def test_strong_hand_does_not_fold_to_a_bet_nobody_makes():
    """The first player holds only air, so he never bets in the solution; the answer to his bet
    must be trained all the same."""
    board = ["Qs", "8h", "3d", "5c", "Jh"]
    air = [("4c2d", 1.0), ("4h2c", 1.0), ("6d2h", 1.0)]
    others = some_range(150, 2) + [("Th9h", 1.0)]
    m = MultiwaySolve(board, [air, others, others], 30, 190, iterations=100)
    assert m.strategy((2,), ("9h", "Th"))[0] < 0.05


def test_ranges_after_follow_the_actions():
    m = MultiwaySolve(["Qs", "8h", "3d"], [some_range(80, k) for k in range(3)], 30, 190, iterations=20)
    path = (1, 0)  # first player bets, second folds
    after = [sum(w for _, w in r) for r in m.ranges_after(path)]
    before = [w.sum() for w in m.weights]
    assert after[0] < before[0] and after[1] < before[1] and after[2] == pytest.approx(before[2])


def test_translate_nearest_size_and_missing_raise():
    nodes = build_tree(3, 30, 190, MultiShape())
    root = nodes[0]
    assert translate(root, "bet", 11, False) == 1 and translate(root, "bet", 25, False) == 2
    assert translate(root, "check", 0, False) == 0
    vs_raise = nodes[nodes[root.children[1]].children[2]]
    assert translate(vs_raise, "raise", 150, False) is None


# ------------------------------------------------------------------------------- reads
def test_fit_moves_the_hands_that_lose_least():
    n = 200
    strength = np.linspace(0, 1, n)
    # folding is worth 0, calling gains with strength
    value = np.stack([np.zeros(n), 10 * (strength - 0.5)])
    reach = np.random.default_rng(0).random(n)
    s = fit_shares(value, reach, np.array([0.2, 0.8]), np.zeros(2), soft=0.1)
    assert (s * reach).sum(1) / reach.sum() == pytest.approx([0.2, 0.8], abs=0.005)
    assert s[0, :30].min() > 0.9 and s[1, 50:].min() > 0.9  # the weakest fold


def test_top_share_takes_the_best_hands():
    got = top_share(np.array([[0.25, 0.25, 0.0, 0.5]]), 0.6)
    assert got[0] == pytest.approx([0, 0.4, 1, 1])


def station(street, role, situation):
    return np.array([0.1, 0.85, 0.05]) if situation.startswith("facing") else np.array([0, 0.9, 0.1])


def shares(m, path):
    s, r = m.node_strategy(path), m.ranges_after(path)[m.node(path).player]
    w = np.array([x for _, x in r])
    return (s * w).sum(1) / w.sum()


BOARD = ["Qs", "8h", "3d", "5c"]


@pytest.mark.parametrize("board", [BOARD, [*BOARD, "2s"]])
def test_a_read_player_plays_his_read_and_we_stop_bluffing(board):
    ranges = [some_range(250, k) for k in range(3)]
    kw = dict(pot=30, stack=190, iterations=80)
    free = MultiwaySolve(board, ranges, **kw)
    reads = {0: SeatRead(station, 1.0), 1: SeatRead(station, 1.0)}
    held = MultiwaySolve(board, ranges, **kw, reads=reads, aggressor=2)
    assert shares(held, (0, 0, 2)) == pytest.approx([0.1, 0.85, 0.05], abs=0.04)
    assert shares(held, ())[0] == pytest.approx(0.9, abs=0.04)
    assert shares(free, (0, 0, 2))[0] > 0.4  # he would fold far more in equilibrium
    # the weakest third of the hands: bet as bluffs in equilibrium, not here
    rank = [evaluate_cards(c[:2], c[2:], *board) for c in held.combos[2]]  # lower is better
    weak = np.argsort(rank)[-len(rank) // 3 :]
    bluffs = [1 - m.node_strategy((0, 0))[0][weak].mean() for m in (free, held)]
    assert bluffs[1] < 0.6 * bluffs[0]


def test_half_trusted_read_lands_between():
    ranges = [some_range(250, k) for k in range(3)]
    fold = [
        shares(
            MultiwaySolve(
                [*BOARD, "2s"], ranges, 30, 190, iterations=80, reads={0: SeatRead(station, t)}, aggressor=2
            ),
            (0, 0, 2),
        )[0]
        for t in (0.0, 0.5, 1.0)
    ]
    assert fold[0] > fold[1] + 0.1 > fold[2] + 0.2


def test_no_target_means_no_change():
    ranges = [some_range(80, k) for k in range(3)]
    a = MultiwaySolve(BOARD[:3], ranges, 30, 190, iterations=15)
    b = MultiwaySolve(
        BOARD[:3], ranges, 30, 190, iterations=15, reads={0: SeatRead(lambda *_: None, 0.5)}, aggressor=1
    )
    assert np.allclose(a.node_strategy(()), b.node_strategy(()))


def test_decisions_get_the_read_of_their_situation():
    seen = []

    def targets(*cell):
        seen.append(cell)
        return None

    ranges = [some_range(30, k) for k in range(3)]
    reads = {p: SeatRead(targets, 0.5) for p in range(3)}
    MultiwaySolve(BOARD[:3], ranges, 30, 190, iterations=1, reads=reads, aggressor=1)
    # first player calls before the raiser, last player after him; "turn" for the rest of the hand
    want = {"donk", "probe", "facing_bet", "facing_raise"}
    assert {c[2] for c in seen if c[:2] == ("flop", "caller")} == want
    assert {c[2] for c in seen if c[:2] == ("flop", "aggressor")} == {"no_bet", "facing_bet", "facing_raise"}
    assert {c[0] for c in seen} == {"flop", "turn"}
    for aggressor, role in ((None, "limped"), (-1, "caller")):
        seen.clear()
        MultiwaySolve(BOARD[:3], ranges, 30, 190, iterations=1, reads=reads, aggressor=aggressor)
        assert {c[1] for c in seen} == {role}


# ------------------------------------------------------------------------------- agent
class _NoTree(LazyPreflop):
    def __init__(self, n=3):
        super().__init__(GTOpenClient("http://127.0.0.1:9"), PreflopGame.ring(n, 100))

    def node(self, path):
        return None


def agent(**kw):
    a = RingGtoAgent(GTOpenClient("http://127.0.0.1:9"), _NoTree(), seed=1, multiway_iterations=3, **kw)
    a._hand_id, a._broken = "h1", False
    a._pf = a.preflop
    return a


def obs(street, board, actions, stacks=(190, 190, 190), bets=(0, 0, 0), folded=(), pot=30, hole=("Ah", "Ad")):
    """Hero is seat 1; seat 0 is the button, so the postflop order is 1, 2, 0."""
    players = tuple(PlayerView(s, f"p{s}", stacks[s], bets[s], s in folded, False) for s in range(3))
    call = max(bets) - bets[1]
    legal = LegalActions(call > 0, call == 0, call, max(2, 2 * max(bets)), stacks[1] + bets[1], call > 0)
    return Observation("h1", 1, hole, board, street, pot + sum(bets), players, 0, 1, 2, tuple(actions), legal)


def rec(street, seat, kind, to=0):
    return ActionRecord(street, seat, kind, to, to, False)


FLOP = ("Ac", "7d", "2h")


def test_search_is_off_by_default():
    a = agent()
    a.act(obs(Street.FLOP, FLOP, []))
    assert a.stats["multiway_decisions"] == 1 and a.stats["mw_search_decisions"] == 0


def test_search_answers_flop_and_turn_and_reuses_the_solve():
    a = agent(multiway_search=True)
    a.act(obs(Street.FLOP, FLOP, []))
    assert a.stats["mw_solves_flop"] == 1 and a.stats["multiway_decisions"] == 0
    assert a._mw_seats == [1, 2, 0]
    F = Street.FLOP
    acts = [rec(F, 1, ActionKind.CHECK), rec(F, 2, ActionKind.CHECK), rec(F, 0, ActionKind.BET, 10)]
    a.act(obs(F, FLOP, acts, stacks=(180, 190, 190), bets=(10, 0, 0)))
    assert a.stats["mw_solves_flop"] == 1 and a.stats["mw_search_decisions"] == 2
    acts += [rec(F, 1, ActionKind.CALL, 10), rec(F, 2, ActionKind.CALL, 10)]
    a.act(obs(Street.TURN, (*FLOP, "9s"), acts, stacks=(180, 180, 180), pot=60))
    assert a.stats["mw_solves_turn"] == 1 and a.stats["mw_search_decisions"] == 3
    # the bettor's range narrowed: he does not hold every hand with weight one any more
    assert min(w for _, w in a._mw_ranges[0]) < 0.9


def test_odd_bet_size_gets_its_own_action():
    a = agent(multiway_search=True)
    F = Street.FLOP
    acts = [rec(F, 1, ActionKind.CHECK), rec(F, 2, ActionKind.BET, 60)]
    a.act(obs(F, FLOP, acts[:0]))
    a.act(obs(F, FLOP, acts, stacks=(190, 190, 130), bets=(0, 0, 60)))
    assert a.stats["mw_search_resized"] == 1
    assert ("bet", 60.0) in a._mw.node((0,)).actions


def test_two_left_on_the_turn_hands_over_to_the_heads_up_solve(monkeypatch):
    a = agent(multiway_search=True)
    F = Street.FLOP
    a.act(obs(F, FLOP, []))
    seen = {}

    def start(o):
        seen["ranges"] = a._solve.ranges_after(a._replay(o, F, a._solve), list(o.board))
        seen["me"] = a._player(o, 1)
        return False

    monkeypatch.setattr(a, "_start_street", start)
    acts = [
        rec(F, 1, ActionKind.BET, 10),
        rec(F, 2, ActionKind.FOLD),
        rec(F, 0, ActionKind.CALL, 10),
    ]
    a.act(obs(Street.TURN, (*FLOP, "9s"), acts, stacks=(180, 180, 190), folded=(2,), pot=50))
    assert a.stats["mw_search_to_heads_up"] == 1 and seen["me"] == 0
    assert isinstance(a._solve, _HandOff) and all("9s" not in r for r in seen["ranges"])


def test_second_raise_goes_to_the_rule():
    a = agent(multiway_search=True)
    F = Street.FLOP
    a.act(obs(F, FLOP, []))
    acts = [
        rec(F, 1, ActionKind.BET, 10),
        rec(F, 2, ActionKind.RAISE, 40),
        rec(F, 0, ActionKind.RAISE, 120),
    ]
    a.act(obs(F, FLOP, acts, stacks=(70, 180, 150), bets=(120, 10, 40)))
    assert a.stats["mw_search_off_tree"] == 1 and a.stats["multiway_decisions"] == 1


def reading_agent(**kw):
    a = RingOffsetGtoAgent(
        GTOpenClient("http://127.0.0.1:9"),
        _NoTree(),
        seed=1,
        multiway_search=True,
        multiway_iterations=3,
        trust=0.3,
        trust_ramp=200,
        **kw,
    )
    a._hand_id, a._broken, a._pf = "h1", False, a.preflop
    return a


def know(a, name, hands=100):
    t = a.read_on(name)
    t.version, t.read_hands, t.hands = 1, hands, hands
    t._cells = {
        ("postflop", role, sit): RoleCounts([5, 90, 5])
        for role in ("caller", "limped", "aggressor")
        for sit in ("facing_bet", "no_bet", "donk", "probe")
    }
    t._cells["preflop", "preflop", "vs_open"] = RoleCounts([10, 85, 5])
    assert isinstance(t, ReadTracker)


def test_search_uses_the_reads_it_has():
    a = reading_agent()
    know(a, "p2")
    a.act(obs(Street.FLOP, FLOP, [rec(Street.PREFLOP, 0, ActionKind.RAISE, 5)]))
    assert list(a._mw.reads) == [1] and a._mw.reads[1].trust == pytest.approx(0.15)
    assert a._mw._aggressor == 2 and a.stats["mw_read_players"] == 1
    b = reading_agent(multiway_reads=False)
    know(b, "p2")
    b.act(obs(Street.FLOP, FLOP, []))
    assert not b._mw.reads and b._mw._aggressor is None


def test_search_starts_from_the_preflop_read(monkeypatch):
    a = reading_agent(pf_reads=True)
    know(a, "p2")
    monkeypatch.setattr(a, "_pf_path", lambda o: ())
    asked = []

    def reach(sol, path, pos, targets, weight):
        asked.append((pos, targets("vs_open") is not None, weight))
        return np.array([1.0] + [0.0] * 168)

    monkeypatch.setattr("apai.agents.ring_gto.villain_reach", reach)
    a.act(obs(Street.FLOP, FLOP, []))
    assert asked == [("BB", True, 1.0)] and a.stats["mw_read_ranges"] == 1
    assert len(a._mw_ranges[2]) < 13 < len(a._mw_ranges[0])

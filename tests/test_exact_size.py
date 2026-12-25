"""The opponent's real bet size on the turn and river (HeadsUpGtoAgent.exact_size)."""

from types import SimpleNamespace

import pytest

from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.core.types import ActionKind as K
from apai.core.types import ActionRecord, Street
from apai.solvers.gtopen import GTOpenClient, GTOpenError
from apai.solvers.postflop import TURN_RIVER_TREE, StreetSolve

POT, STACK = 40, 180
BET, JAM = 0.75 * POT, STACK


def _tree(bet=BET):
    """OOP to act; after a check IP may bet. Each player: check, one bet size, all-in."""
    acts = [{"kind": "check"}, {"kind": "bet"}, {"kind": "bet"}]
    nodes = {(): {"node_type": "action", "player": 0, "actions": acts, "put": [20, 20]}}
    chk = (("action", 0),)
    nodes[chk] = {"node_type": "action", "player": 1, "actions": acts, "put": [20, 20]}
    for i, size in ((1, bet), (2, JAM)):
        nodes[(("action", i),)] = {"node_type": "action", "player": 1, "actions": [], "put": [20 + size, 20]}
        nodes[chk + (("action", i),)] = {
            "node_type": "action",
            "player": 0,
            "actions": [],
            "put": [20, 20 + size],
        }
    s = StreetSolve.__new__(StreetSolve)
    s._cache, s.root_put = nodes, [20, 20]
    return s


def _obs(*actions, seat=1, street=Street.RIVER):
    """Seat 0 is the big blind (OOP), seat 1 the button. actions: (seat, kind, to)."""
    bets = {0: 0, 1: 0}
    for s, _, to in actions:
        bets[s] = to
    return SimpleNamespace(
        street=street,
        seat=seat,
        button=1,
        pot=POT + sum(bets.values()),
        players=[SimpleNamespace(stack=STACK - bets[i], street_bet=bets[i]) for i in (0, 1)],
        actions=[ActionRecord(street, s, k, to, to) for s, k, to in actions],
    )


def _agent(solve=None):
    a = HeadsUpGtoAgent(GTOpenClient("http://127.0.0.1:9"), exact_size=True)
    a._solve = solve or _tree()
    return a


@pytest.mark.parametrize(
    "to,expected",
    [(3, (0, 7.5)), (10, (0, 25.0)), (24, None), (30, None), (37, None), (60, (0, 150.0)), (160, None)],
)
def test_only_a_bet_far_from_the_tree_sizes_is_off_tree(to, expected):
    assert _agent()._off_tree_bet(_obs((0, K.BET, to))) == expected


def test_off_tree_bet_after_a_check_and_never_our_own():
    a = _agent()
    assert a._off_tree_bet(_obs((0, K.CHECK, 0), (1, K.BET, 3), seat=0)) == (1, 7.5)
    assert a._off_tree_bet(_obs((0, K.BET, 3), (1, K.RAISE, 40), seat=0)) is None  # we bet first
    assert a._off_tree_bet(_obs((0, K.CHECK, 0))) is None


def test_solves_again_once_with_the_real_size():
    a, seen = _agent(), []

    def start(obs):
        seen.append(a._real_bet)
        a._solve = _tree(bet=3)
        return True

    a._start_street = start
    obs = _obs((0, K.BET, 3))
    assert a._solve_real_bet(obs) and a._solve_real_bet(obs)
    assert seen == [(0, 7.5)] and a.stats["exact_size_river"] == 1
    assert a._replay(obs, Street.RIVER, a._solve) == (("action", 1),)


def test_goes_back_to_the_plain_tree_when_the_new_solve_fails():
    a, seen = _agent(), []

    def start(obs):
        seen.append(a._real_bet)
        if a._real_bet:
            raise GTOpenError("tree too large")
        return True

    a._start_street = start
    assert a._solve_real_bet(_obs((0, K.BET, 3)))
    assert seen == [(0, 7.5), None]
    assert a.stats["exact_size_errors"] == 1 and "exact_size" not in a.stats


def test_the_flop_keeps_its_tree():
    a = _agent()
    a._start_street = lambda obs: pytest.fail("solved again")
    assert a._solve_real_bet(_obs((0, K.BET, 3), street=Street.FLOP))


def test_solve_replaces_only_that_players_bet_on_this_street():
    class Client:
        def build_spot(self, spot):
            self.spot = spot

        def solve(self, **kw):
            return {}

        def node(self, path):
            return {"put": [20, 20]}

    c = Client()
    StreetSolve.solve(c, "2c 7d 9h Js".split(), "AA", "KK", 40, 180, TURN_RIVER_TREE, 10, bets={0: [8]})
    assert [s.bet for s in c.spot.oop] == [[33], [8], [75]]
    assert [s.raise_ for s in c.spot.oop] == [[100]] * 3
    assert [s.bet for s in c.spot.ip] == [[33], [66], [75]]
    assert [s.bet for s in TURN_RIVER_TREE.sizes] == [[33], [66], [75]]

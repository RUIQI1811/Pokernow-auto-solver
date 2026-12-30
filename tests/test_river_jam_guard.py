"""No thin river jams on the read's word (OffsetGtoAgent.river_jam_guard)."""

from types import SimpleNamespace

import pytest

import apai.agents.offset_gto as og
from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.agents.hand_strength import river_strength
from apai.core.types import Action, Street
from apai.features.roles import RoleCounts
from apai.solvers.gtopen import GTOpenClient, GTOpenError
from apai.solvers.postflop import StreetSolve

POT, STACK, SMALL = 40, 180, 30
JAM = Action.bet(STACK)
BOARD = ("2c", "7d", "9h", "Js", "3c")
NUTS, THIN, AIR = ("Tc", "8c"), ("Jd", "4h"), ("5h", "4h")  # beat all, 85-90%, almost none
CHECK_P, SMALL_P, JAM_P = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


class River(StreetSolve):
    """First to act on the river: check, bet 3/4 pot or jam, with the same plan for every hand."""

    def __init__(self, plan):
        self.plan, self._cache = plan, {}

    def node(self, path):
        acts = [{"kind": k} for k in ("check", "bet", "bet")]
        return {"node_type": "action", "player": 0, "actions": acts}

    def strategy(self, path, player, hole):
        return list(self.plan)

    def street_commit(self, path, player):
        return (0, SMALL, STACK)[path[-1][1]]


def obs(hole=THIN, street=Street.RIVER, his_stack=STACK, max_to=STACK):
    players = [SimpleNamespace(seat=i, stack=s, street_bet=0, folded=False, name=n)
               for i, (s, n) in enumerate(((STACK, "me"), (his_stack, "him")))]  # fmt: skip
    legal = SimpleNamespace(
        can_check=True, call_amount=0, min_raise_to=2, max_raise_to=max_to, facing_bet=False
    )
    return SimpleNamespace(
        street=street, seat=0, button=1, pot=POT, players=players, me=players[0], hole_cards=hole,
        board=BOARD[: 5 if street is Street.RIVER else 4], legal=legal, actions=[],
    )  # fmt: skip


@pytest.fixture
def build(monkeypatch):
    """An agent whose river solve plays ``gto`` and, once locked to the read, ``read``."""

    def make(guard, read=JAM_P, gto=CHECK_P, locked=1, fail_from=99):
        solves = []

        def plain(self, _):
            solves.append("gto")
            if len(solves) >= fail_from:
                raise GTOpenError("tree too large")
            self._solve, self._solve_street = River(gto), _.street
            return True

        tracker = og.ReadTracker("him")
        tracker._cells = {("postflop", "caller", "facing_bet"): RoleCounts([30, 0, 0])}
        client = GTOpenClient("http://127.0.0.1:9")
        agent = og.OffsetGtoAgent(client, tracker, trust=0.3, river_jam_guard=guard)
        monkeypatch.setattr(HeadsUpGtoAgent, "_start_street", plain)
        monkeypatch.setattr(og, "villain_nodes", lambda *a, **k: [])
        monkeypatch.setattr(og, "apply_locks", lambda *a, **k: SimpleNamespace(locked=locked))
        monkeypatch.setattr(client, "_call", lambda *a: None)
        monkeypatch.setattr(client, "solve", lambda **k: setattr(agent._solve, "plan", read))
        monkeypatch.setattr(River, "spot", None, raising=False)
        monkeypatch.setattr(agent, "_player", lambda o, seat: seat)
        monkeypatch.setattr(agent, "_preflop_aggressor", lambda o: 0)
        monkeypatch.setattr(agent, "_replay", lambda *a: ())
        agent.solves = solves
        return agent

    return make


def test_river_strength_counts_every_hand_he_could_hold():
    assert river_strength(NUTS, BOARD) == pytest.approx(1, abs=0.01)
    assert 0.8 < river_strength(THIN, BOARD) < 0.9
    assert river_strength(AIR, BOARD) < 0.1
    assert river_strength(("2h", "3h"), ("Ts", "Js", "Qs", "Ks", "As")) == 0.5  # the board plays


def test_guard_swaps_a_thin_jam_and_keeps_gto_for_the_rest_of_the_river(build):
    agent = build(0.9)
    assert agent._postflop_action(obs()) == Action.check()
    assert agent.stats["river_jam_guard"] == agent.stats["river_jam_guard_changed"] == 1
    assert agent._postflop_action(obs()) == Action.check() and agent.solves == ["gto", "gto"]


@pytest.mark.parametrize(
    "case",
    [
        dict(guard=None),  # off
        dict(guard=0.9, hole=NUTS),  # good enough
        dict(guard=0.9, read=SMALL_P, action=Action.bet(SMALL)),  # no jam
        dict(guard=0.9, locked=0, gto=JAM_P),  # nothing locked: this is GTO's own jam
        dict(guard=0.9, street=Street.TURN),
    ],
)
def test_everything_else_is_left_alone(build, case):
    kw = {k: case[k] for k in ("read", "gto", "locked") if k in case}
    at = {k: case[k] for k in ("hole", "street") if k in case}
    agent = build(case["guard"], **kw)
    assert agent._postflop_action(obs(**at)) == case.get("action", JAM)
    assert agent.solves == ["gto"] and not any("guard" in k for k in agent.stats)


def test_gto_may_jam_the_same_hand(build):
    agent = build(0.9, gto=JAM_P)
    assert agent._postflop_action(obs()) == JAM
    assert agent.stats["river_jam_guard"] == 1 and not agent.stats["river_jam_guard_changed"]


def test_a_bet_that_puts_a_shorter_opponent_all_in_is_a_jam(build):
    agent = build(0.9, read=SMALL_P)
    assert agent._postflop_action(obs(his_stack=SMALL)) == Action.check()


def test_solver_error_keeps_the_jam_and_solves_again_next_time(build):
    agent = build(0.9, fail_from=2)
    assert agent._postflop_action(obs()) == JAM
    assert agent.stats["river_jam_guard_errors"] == 1 and agent._solve_street is None


@pytest.mark.parametrize("guard", [None, 0.9])
def test_off_and_untouched_hands_draw_the_same_random_numbers(build, guard):
    mixed = (0.4, 0.6, 0.0)
    agent, plain = build(guard, read=mixed), build(None, read=mixed)
    for a in (agent, plain):
        a.rng.seed(7)
    assert [agent._postflop_action(obs()) for _ in range(20)] == [
        plain._postflop_action(obs()) for _ in range(20)
    ]
    assert agent.rng.getstate() == plain.rng.getstate()

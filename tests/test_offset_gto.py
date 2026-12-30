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


def test_offset_street_uses_base_and_resolve_iterations(monkeypatch):
    import apai.agents.offset_gto as og
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.solvers.gtopen import GTOpenClient
    from apai.solvers.postflop import StreetSolve

    tr = ReadTracker("b")
    tr._cells = {("postflop", "caller", "facing_bet"): RoleCounts([30, 0, 0])}
    client = GTOpenClient("http://127.0.0.1:9")
    agent = og.OffsetGtoAgent(
        client,
        tr,
        trust=0.3,
        base_iterations={Street.FLOP: 20},
        resolve_iterations={Street.FLOP: 30},
    )
    seen = {}

    def plain(self, obs):
        seen["base"] = self.iterations[Street.FLOP]
        self._solve = StreetSolve.__new__(StreetSolve)
        self._solve._cache = {"x": 1}
        return True

    calls = []
    monkeypatch.setattr(HeadsUpGtoAgent, "_start_street", plain)
    monkeypatch.setattr(og, "villain_nodes", lambda *a, **k: ["node"])
    monkeypatch.setattr(og, "apply_locks", lambda *a, **k: type("R", (), {"locked": 1})())
    monkeypatch.setattr(og.OffsetGtoAgent, "_player", lambda self, obs, seat: 0)
    monkeypatch.setattr(client, "_call", lambda *a: calls.append(a))
    monkeypatch.setattr(client, "solve", lambda **k: seen.setdefault("resolve", k["max_iterations"]))

    obs = type("Obs", (), {"street": Street.FLOP, "seat": 0, "actions": []})()
    assert agent._start_street(obs)
    assert seen == {"base": 20, "resolve": 30}
    assert agent.iterations[Street.FLOP] == 60  # the played GTO solve keeps its own count
    assert agent.base_iterations[Street.TURN] == agent.iterations[Street.TURN]
    assert calls[0][1] == "/api/trust" and calls[0][2] == {"trust": 0.3}
    assert agent._solve._cache == {}


def test_gto_agent_plays_by_rule_when_a_street_solve_fails(monkeypatch):
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.agents.offset_gto import OffsetGtoAgent
    from apai.solvers.gtopen import GTOpenClient, GTOpenError

    def too_large(self, obs):
        raise GTOpenError("tree too large")

    # the offset agent's own fallback re-runs the plain solve, which can fail the same way
    monkeypatch.setattr(HeadsUpGtoAgent, "_start_street", too_large)
    tr = ReadTracker("b")
    tr._cells = {("postflop", "caller", "facing_bet"): RoleCounts([30, 0, 0])}
    for agent in (
        HeadsUpGtoAgent(GTOpenClient("http://127.0.0.1:9")),
        OffsetGtoAgent(GTOpenClient("http://127.0.0.1:9"), tr),
    ):
        obs = type("Obs", (), {"street": Street.TURN})()
        assert agent._postflop_action(obs) is None  # act() then plays the rule fallback
        assert agent.stats["solve_errors"] == 1


def _solve_with(nodes):
    from apai.solvers.postflop import StreetSolve

    s = StreetSolve.__new__(StreetSolve)
    s._cache = dict(nodes)
    return s


def test_raise_beyond_the_tree_is_answered_against_the_continuing_range():
    from types import SimpleNamespace

    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.core.types import ActionKind, LegalActions
    from apai.solvers.gtopen import GTOpenClient

    # villain (player 0) faced our raise with fold/call; the tree has no re-raise, so his
    # re-raise was read as the call and the tree's flop is over (chance node)
    hands = [
        {"combo": "7c2d", "reach": 1.0, "strategy": [0.9, 0.1]},
        {"combo": "8h3s", "reach": 1.0, "strategy": [1.0, 0.0]},
    ]
    path = (("action", 0), ("action", 1))
    solve = _solve_with(
        {
            path[:1]: {"node_type": "action", "player": 0, "players": [{"hands": hands}, {"hands": []}]},
            path: {"node_type": "chance"},
        }
    )
    assert solve.actor_range(path) == [("7c2d", 0.1), ("8h3s", 0.0)]

    agent = HeadsUpGtoAgent(GTOpenClient("http://127.0.0.1:9"))
    agent._solve = solve
    legal = LegalActions(True, False, 40, 100, 180, True)
    obs = SimpleNamespace(
        hole_cards=("Ah", "Ad"), board=("Kc", "9d", "4s"), street=Street.FLOP, pot=100, legal=legal
    )
    act = agent._beyond_tree(obs, path)
    assert act.kind is ActionKind.RAISE and act.amount == 180  # far ahead of 72: jam
    assert agent.stats["beyond_tree_flop"] == 1

    # the same raise met with a hand that is behind and has no odds: fold
    hands[0]["combo"] = "KdKh"
    obs.hole_cards = ("5h", "6h")
    obs.board = ("Kc", "9d", "2s")
    assert agent._beyond_tree(obs, path).kind is ActionKind.FOLD


def test_first_read_refreshes_early_then_every_refresh():
    tr = ReadTracker("b", refresh=6, min_chances=1, first_read=2)
    versions = []
    for i in range(12):
        tr.observe(_hand(i))
        versions.append((tr.version, tr.read_hands))
    # reads at 2, 4 (early), 6, 12 (every refresh); none at 8 or 10
    assert versions[1] == (1, 2) and versions[3] == (2, 4) and versions[5] == (3, 6)
    assert versions[9] == (3, 6) and versions[11] == (4, 12)


def test_tracker_state_roundtrip_keeps_read_hands():
    tr = ReadTracker("b", refresh=6, min_chances=1, first_read=2)
    for i in range(5):
        tr.observe(_hand(i))
    again = ReadTracker("b", refresh=6, min_chances=1, first_read=2)
    again.restore(tr.state())
    assert (again.hands, again.version, again.read_hands) == (5, 2, 4)
    assert again.summary() == tr.summary()
    old = tr.state()
    del old["read_hands"]  # checkpoints written before read_hands existed
    again.restore(old)
    assert again.read_hands == 0


def test_trust_ramp_scales_trust_by_hands_behind_the_read():
    import apai.agents.offset_gto as og
    from apai.solvers.gtopen import GTOpenClient

    tr = ReadTracker("b", refresh=200, first_read=50)
    agent = og.OffsetGtoAgent(GTOpenClient("http://127.0.0.1:9"), tr, trust=0.3, trust_ramp=200)
    for hands, want in [(50, 0.075), (100, 0.15), (200, 0.3), (400, 0.3)]:
        tr.read_hands = hands
        assert abs(agent.effective_trust() - want) < 1e-9
    agent.trust_ramp = None
    tr.read_hands = 50
    assert agent.effective_trust() == 0.3


def test_trust_keeps_rising_past_the_ramp_to_trust_max():
    import apai.agents.offset_gto as og
    from apai.solvers.gtopen import GTOpenClient

    tr = ReadTracker("b", refresh=200, first_read=50)
    agent = og.OffsetGtoAgent(
        GTOpenClient("http://127.0.0.1:9"), tr, trust=0.3, trust_ramp=200, trust_max=0.6, trust_max_hands=1000
    )
    for hands, want in [(50, 0.075), (200, 0.3), (400, 0.375), (600, 0.45), (1000, 0.6), (3000, 0.6)]:
        tr.read_hands = hands
        assert abs(agent.effective_trust() - want) < 1e-9
    assert og.ramped_trust(0.3, 50, None, 0.6, 1000) == 0.315


def test_bounds_follow_the_same_cells_and_narrow_with_evidence():
    from apai.agents.offset_gto import bounds_from_counts

    few = {("flop", "caller", "facing_bet"): RoleCounts([2, 18, 0])}
    many = {("flop", "caller", "facing_bet"): RoleCounts([20, 180, 0])}
    lo_f, hi_f = bounds_from_counts(few)("flop", "caller", "facing_bet")
    lo_m, hi_m = bounds_from_counts(many)("flop", "caller", "facing_bet")
    assert hi_m[FOLD] - lo_m[FOLD] < hi_f[FOLD] - lo_f[FOLD]
    assert lo_m[FOLD] < 0.1 < hi_m[FOLD]
    # turn has no counts of its own: falls back like the targets do, or None
    assert bounds_from_counts(few)("turn", "caller", "facing_bet") is None
    merged = {**few, ("postflop", "caller", "facing_bet"): RoleCounts([2, 18, 0])}
    assert bounds_from_counts(merged)("turn", "caller", "facing_bet") is not None


def test_ci_level_passes_bounds_to_the_locks(monkeypatch):
    import apai.agents.offset_gto as og
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.solvers.gtopen import GTOpenClient
    from apai.solvers.postflop import StreetSolve

    tr = ReadTracker("b")
    tr._cells = {("postflop", "caller", "facing_bet"): RoleCounts([30, 0, 0])}
    client = GTOpenClient("http://127.0.0.1:9")
    agent = og.OffsetGtoAgent(client, tr, trust=0.3, ci_level=0.9)

    def plain(self, obs):
        self._solve = StreetSolve.__new__(StreetSolve)
        self._solve._cache = {}
        return True

    seen = {}

    def locks(*a, **k):
        seen["bounds"] = k.get("bounds")
        return type("R", (), {"locked": 0, "gated": 2})()

    monkeypatch.setattr(HeadsUpGtoAgent, "_start_street", plain)
    monkeypatch.setattr(og, "villain_nodes", lambda *a, **k: ["node"])
    monkeypatch.setattr(og, "apply_locks", locks)
    monkeypatch.setattr(og.OffsetGtoAgent, "_player", lambda self, obs, seat: 0)
    obs = type("Obs", (), {"street": Street.FLOP, "seat": 0, "actions": []})()
    assert agent._start_street(obs)
    lo, hi = seen["bounds"]("flop", "caller", "facing_bet")
    assert hi[FOLD] > lo[FOLD] > 0.5
    assert agent.stats["offset_gated_nodes"] == 2


def test_size_buckets_follow_the_pokernow_buttons():
    from apai.features.roles import size_bucket

    assert [size_bucket(f) for f in (0.33, 0.5, 0.66, 0.75, 1.0, 1.4, 1.5, 8)] == [
        "50",
        "50",
        "75",
        "75",
        "100",
        "100",
        "allin",
        "allin",
    ]


def test_read_by_size_never_carries_a_small_bet_fold_rate_to_a_jam():
    tr = ReadTracker("b", refresh=3, min_chances=2, by_size=True)
    for i in range(3):
        tr.observe(_hand(i))  # b folds to a 4-chip bet into 12: a 1/3-pot bet -> "50"
    s = tr.summary()
    assert s["flop/caller/facing_bet@50"] == [3, 0, 0]
    assert s["postflop/caller/facing_bet@50"] == [3, 0, 0]
    assert s["flop/caller/facing_bet"] == [3, 0, 0]  # all sizes together: the size_prior base
    tg = tr.targets()
    assert tg("flop", "caller", "facing_bet@50")[FOLD] > 0.5
    assert np.allclose(tg("turn", "caller", "facing_bet@50"), tg("flop", "caller", "facing_bet@50"))
    # no read at other sizes: those nodes stay at the solved strategy
    assert tg("flop", "caller", "facing_bet@allin") is None
    assert tg("flop", "caller", "facing_bet@100") is None
    assert tg("flop", "caller", "donk") is not None  # unsized situations as before
    again = ReadTracker("b", refresh=3, by_size=True)
    again.restore(tr.state())
    assert again.summary() == s


def test_size_prior_starts_a_thin_size_from_the_all_sizes_read():
    tr = ReadTracker("b", refresh=3, min_chances=2, by_size=True, size_prior=10)
    for i in range(3):
        tr.observe(_hand(i))  # three folds facing 1/3 pot, nothing at other sizes
    tg = tr.targets()
    allsizes = ReadTracker("b", refresh=3, min_chances=2)
    for i in range(3):
        allsizes.observe(_hand(i))
    unsized = allsizes.targets()("flop", "caller", "facing_bet")
    # no jam seen yet: the jam node gets the all-sizes read, as without size buckets
    assert np.allclose(tg("flop", "caller", "facing_bet@allin"), unsized)
    # the size that was seen moves on from it toward its own counts
    assert tg("flop", "caller", "facing_bet@50")[FOLD] > unsized[FOLD]
    assert tr.bounds()("flop", "caller", "facing_bet@allin") is not None

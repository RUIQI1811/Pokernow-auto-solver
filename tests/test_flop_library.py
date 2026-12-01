"""Flop library tests. The integration tests need GTOpen (see tests/test_solvers.py)."""

import itertools
import os

import pytest

from apai.solvers.flop_library import (
    _PERMS,
    COMBOS,
    DECK,
    _apply,
    all_canonical_flops,
    canonical_flop,
    combo_index,
)


def test_1755_canonical_flops():
    assert len(all_canonical_flops()) == 1755
    assert len(COMBOS) == 1326 and len(set(COMBOS)) == 1326


def test_canonical_flop_is_suit_invariant():
    for flop in [("Qs", "7h", "2d"), ("Th", "9h", "8c"), ("As", "Ad", "5s"), ("4c", "4d", "4h")]:
        canon = {canonical_flop(_apply(p, flop))[0] for p in _PERMS}
        assert len(canon) == 1
        c, perm = canonical_flop(flop)
        assert sorted(_apply(perm, flop)) == sorted(c[i : i + 2] for i in range(0, 6, 2))


def test_combo_index_ignores_order():
    for a, b in itertools.islice(itertools.combinations(DECK, 2), 0, 1326, 97):
        assert combo_index(a, b) == combo_index(b, a)


# ------------------------------------------------------------------ integration
@pytest.fixture(scope="module")
def client():
    from apai.solvers.gtopen import GTOpenClient, GTOpenServer, find_binary

    if os.environ.get("GTOPEN_URL"):
        yield GTOpenClient(os.environ["GTOPEN_URL"])
        return
    if find_binary() is None:
        pytest.skip("GTOpen not available (set GTOPEN_URL or GTOPEN_DIR)")
    with GTOpenServer(threads=4) as c:
        yield c


RANGE_OOP = "AA,KK,QQ,JJ,TT,AKs,AQs,KQs,JTs,T9s,98s,76s"
RANGE_IP = "AA,KK,QQ,AKs,AKo,AQs,KJs,QJs,98s,87s"


def test_library_matches_live_solve_under_suit_relabelling(client, tmp_path):
    from apai.solvers.flop_library import FlopEntry, FlopLibrary, build_entry
    from apai.solvers.postflop import FLOP_TREE, StreetSolve

    real = ["Qs", "7h", "2d"]
    canon, perm = canonical_flop(real)
    canon_cards = [canon[i : i + 2] for i in range(0, 6, 2)]
    # Solve the canonical flop, store it, then look it up through the real flop.
    live = StreetSolve.solve(client, canon_cards, RANGE_OOP, RANGE_IP, 10, 100, FLOP_TREE, 60)
    entry = build_entry(client, canon, 10, {"line": "t"})
    lib = FlopLibrary(tmp_path)
    entry.save(lib.path("t", 100, canon))
    loaded = FlopEntry.load(lib.path("t", 100, canon))
    assert set(loaded.nodes) == set(entry.nodes)

    stored = lib.lookup("t", 100, real)
    stored.pot = 10
    inverse = {v: k for k, v in perm.items()}
    for hole in [("As", "Ah"), ("Kd", "Kc"), ("Js", "Ts")]:
        real_hole = tuple(_apply(inverse, hole))
        if any(c in real for c in real_hole):
            continue
        want = live.strategy((), 0, hole)
        got = stored.strategy((), 0, real_hole)
        assert want is not None and got is not None
        assert max(abs(a - b) for a, b in zip(want, got, strict=True)) < 2e-3

    # Same action amounts and the same narrowed ranges after check-check.
    root = live.node(())
    for i, a in enumerate(root["actions"]):
        assert stored.node(())["actions"][i]["kind"] == a["kind"]
        assert abs(stored.street_commit((("action", i),), 0) - live.street_commit((("action", i),), 0)) < 1e-6
    turn_canon, turn_real = "3c", _apply(inverse, ["3c"])[0]
    path = (("action", 0), ("action", 0))
    live_r = live.ranges_after(path + (("card", turn_canon),), [*canon_cards, turn_canon])
    lib_r = stored.ranges_after(path + (("card", turn_real),), [*real, turn_real])

    def parse(r, to_canon):
        out = {}
        for tok in r.split(","):
            c, w = tok.split(":")
            cards = sorted(_apply(perm, [c[:2], c[2:]])) if to_canon else sorted([c[:2], c[2:]])
            out[tuple(cards)] = float(w)
        return out

    for p in (0, 1):
        a, b = parse(live_r[p], False), parse(lib_r[p], True)
        assert set(a) == set(b)
        assert max(abs(a[k] - b[k]) for k in a) < 5e-3

    # Same range for the player who just acted (OOP's first action, then IP's answer).
    for path in ((("action", 1),), (("action", 1), ("action", 1))):
        live_a = {tuple(sorted([c[:2], c[2:]])): w for c, w in live.actor_range(path)}
        lib_a = {tuple(sorted(_apply(perm, [c[:2], c[2:]]))): w for c, w in stored.actor_range(path)}
        top_live, top_lib = max(live_a.values()), max(lib_a.values())
        keys = {k for k, w in live_a.items() if w / top_live > 1e-3}
        assert keys <= set(lib_a)
        assert max(abs(live_a[k] / top_live - lib_a[k] / top_lib) for k in keys) < 5e-3


def test_agent_uses_library_on_the_flop(client, tmp_path):
    from apai.agents import CallingAgent
    from apai.agents.gto_hu import HeadsUpGtoAgent
    from apai.core.types import Street
    from apai.env import TableConfig
    from apai.env.table import Table
    from apai.solvers.flop_library import FlopLibrary, build_entry
    from apai.solvers.gtopen import PostflopSpot, PreflopGame
    from apai.solvers.postflop import FLOP_TREE
    from apai.solvers.preflop import PreflopSolution

    flop = ["Qs", "7h", "2d"]
    canon, _ = canonical_flop(flop)
    lib = FlopLibrary(tmp_path)
    pf = PreflopSolution.solve(client, PreflopGame.heads_up(100))
    for line in ("2-1", "1-0"):
        ex = pf.node(tuple(int(x) for x in line.split("-"))).export
        sizes = FLOP_TREE.sizes
        client.build_spot(
            PostflopSpot(
                canon,
                ex["range_oop"],
                ex["range_ip"],
                ex["pot_bb"] * 2,
                ex["eff_stack_bb"] * 2,
                oop=sizes,
                ip=sizes,
                max_raises=FLOP_TREE.max_raises,
                add_allin=FLOP_TREE.add_allin,
            )
        )
        client.solve(max_iterations=3, target_exploit_pct=50)
        build_entry(client, canon, ex["pot_bb"] * 2, {"line": line}).save(lib.path(line, 100, canon))

    gto = HeadsUpGtoAgent(client, flop_library=lib, iterations={Street.TURN: 20, Street.RIVER: 30})
    # Seat 0 is the button (SB) and gets cards 2 and 4: aces, so it never folds preflop.
    deck = ["8c", "As", "9c", "Ah", "3s", *flop, "4s", "5d", "6s", "Kc", "Jh", "Td", "Tc", "Th", "Ts"]
    table = Table(TableConfig(n_players=2, starting_stack=200))
    h = table.play_hand([gto, CallingAgent("caller")], button=0, deck=deck)
    assert h.board[:3] == flop
    assert any(a.street.value == "flop" for a in h.actions), h.actions
    assert gto.stats["flop_library_hits"] == 1
    assert gto.stats.get("solves_flop", 0) == 0

import numpy as np
import pytest

from apai.agents import CallingAgent, RandomAgent, RuleAgent
from apai.env import TableConfig
from apai.eval import max_drawdown, run_match, summarize
from apai.storage import HandStore


def test_summarize_basic():
    s = summarize([2, -2] * 50, big_blind=2)
    assert s.hands == 100 and s.net_chips == 0 and s.bb_per_100 == 0
    s = summarize([4] * 10, big_blind=2)
    assert s.bb_per_100 == 200 and s.ci95_bb_per_100 == 0
    assert max_drawdown(np.cumsum([1, -3, 2])) == 3
    assert max_drawdown(np.cumsum([-5, 1])) == 5
    with pytest.raises(ValueError):
        summarize([1, 2, 3], big_blind=2, block_size=2)


def test_duplicate_identical_agents_break_exactly_even():
    # Deterministic identical strategies: with every agent playing every seat on the
    # same cards, everyone must end on exactly zero.
    agents = [CallingAgent(f"c{i}") for i in range(6)]
    res = run_match(agents, TableConfig(n_players=6), n_decks=20, seed=1)
    for name in res.names:
        assert sum(res.results[name]) == 0
    assert res.hands == 120


def test_duplicate_blocks_are_zero_sum_and_rotate_seats():
    agents = [RandomAgent(f"r{i}", seed=i) for i in range(3)]
    seen = []
    res = run_match(agents, TableConfig(n_players=3), n_decks=10, seed=2, on_hand=seen.append)
    assert len(seen) == 30
    for d in range(10):
        block = seen[d * 3 : (d + 1) * 3]
        assert len({h.deck_seed for h in block}) == 1
        assert len({h.button for h in block}) == 1
        assert {tuple(h.players) for h in block} == {
            ("r0", "r1", "r2"),
            ("r2", "r0", "r1"),
            ("r1", "r2", "r0"),
        }
    assert sum(sum(v) for v in res.results.values()) == 0


def test_duplicate_requires_reset_stacks():
    with pytest.raises(ValueError):
        run_match(
            [CallingAgent("a"), CallingAgent("b")], TableConfig(n_players=2, stack_mode="persistent"), 1
        )


def test_store_roundtrip(tmp_path):
    hist = []
    agents = [RuleAgent(a, seed=i, samples=40) for i, a in enumerate(["tag", "lag", "station"])]
    run_match(agents, TableConfig(n_players=3), n_decks=10, on_hand=hist.append)
    store = HandStore(tmp_path / "hands.duckdb")
    assert store.add(hist) == 30
    assert store.query("SELECT count(*) FROM hands")[0][0] == 30
    assert store.query("SELECT count(*) FROM seats")[0][0] == 90
    bad = store.query("SELECT hand_id FROM seats GROUP BY hand_id HAVING sum(payoff) <> 0")
    assert bad == []
    n_actions = sum(len(h.actions) for h in hist)
    assert store.query("SELECT count(*) FROM actions")[0][0] == n_actions
    store.close()

    public = HandStore(store_hidden=False)
    public.add(hist)
    assert public.query("SELECT count(*) FROM seats WHERE hole_cards IS NOT NULL")[0][0] == 0
    shown = sum(len(h.shown) for h in hist)
    assert public.query("SELECT count(*) FROM seats WHERE shown_cards IS NOT NULL")[0][0] == shown


def test_hand_seeds_make_hands_independent_of_history():
    def play(first_agent, start_deck=0, hand_seeds=True):
        agents = [first_agent, RuleAgent("maniac", name="m", seed=3)]
        return run_match(
            agents, TableConfig(n_players=2), n_decks=8, seed=4, start_deck=start_deck, hand_seeds=hand_seeds
        ).results["m"]

    full = play(RandomAgent("a", seed=1))
    # a resumed match replays the same hands
    assert play(RandomAgent("a", seed=99), start_deck=5) == full[10:]
    # without hand seeds, the agent's own seed matters
    assert play(RandomAgent("a", seed=1), hand_seeds=False) != play(
        RandomAgent("a", seed=99), hand_seeds=False
    )

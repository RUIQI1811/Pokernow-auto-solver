"""Replay our hands in OpenSpiel's universal_poker (ACPC rules) and compare payoffs.

Two independent rule implementations agreeing on thousands of random hands,
with side pots and short all-ins, is the evidence that the table is right.
"""

import random

import pytest

from apai.agents import RandomAgent
from apai.core import ActionKind
from apai.env import Table, TableConfig

pyspiel = pytest.importorskip("pyspiel")

RANKS, SUITS = "23456789TJQKA", "cdhs"


def card_index(c: str) -> int:
    return RANKS.index(c[0]) * 4 + SUITS.index(c[1])


def replay(h) -> list[float]:
    n = h.n_players
    seat_of = [(h.button + 1 + i) % n for i in range(n)]  # acpc player i == pokerkit index i
    player_of = {s: i for i, s in enumerate(seat_of)}
    stacks = " ".join(str(h.starting_stacks[seat_of[i]]) for i in range(n))
    if n == 2:
        blind, first = f"{h.big_blind} {h.small_blind}", "2 1 1 1"
    else:
        blind, first = " ".join([str(h.small_blind), str(h.big_blind)] + ["0"] * (n - 2)), "3 1 1 1"
    game = pyspiel.load_game(
        f"universal_poker(betting=nolimit,numPlayers={n},numRounds=4,blind={blind},firstPlayer={first},"
        f"numSuits=4,numRanks=13,numHoleCards=2,numBoardCards=0 3 1 1,stack={stacks},bettingAbstraction=fullgame)"
    )
    state = game.new_initial_state()
    chance = [card_index(c) for i in range(n) for c in h.hole_cards[seat_of[i]]]
    chance += [card_index(c) for c in h.board]
    spent = [0] * n  # chips committed before the current street, per acpc player
    street_bet = [0] * n
    street = None
    for a in h.actions:
        if a.kind in (ActionKind.POST_SB, ActionKind.POST_BB):
            street_bet[player_of[a.seat]] = a.to_amount
            continue
        if a.street != street:
            if street is not None:
                spent = [spent[i] + street_bet[i] for i in range(n)]
                street_bet = [0] * n
            street = a.street
        while state.is_chance_node():
            state.apply_action(chance.pop(0))
        p = player_of[a.seat]
        assert state.current_player() == p, (h.hand_id, a)
        if a.kind is ActionKind.FOLD:
            state.apply_action(0)
        elif a.kind in (ActionKind.CHECK, ActionKind.CALL):
            state.apply_action(1)
        else:
            state.apply_action(spent[p] + a.to_amount)  # acpc raise sizes are hand totals
        street_bet[p] = a.to_amount if a.kind is not ActionKind.FOLD else street_bet[p]
    while state.is_chance_node():
        state.apply_action(chance.pop(0))
    assert state.is_terminal()
    returns = state.returns()
    return [returns[player_of[s]] for s in range(n)]


@pytest.mark.parametrize("n", [2, 3, 6, 9])
def test_payoffs_match_universal_poker(n):
    rng = random.Random(100 + n)
    agents = [RandomAgent(f"r{i}", seed=i, p_fold=0.2, p_raise=0.25) for i in range(n)]
    exact = 0
    for k in range(300):
        # fresh table each hand: ACPC cannot post a blind larger than the stack, so no short stacks
        table = Table(TableConfig(n_players=n, starting_stacks=[rng.randint(200, 1000) for _ in range(n)]))
        h = table.play_hand(agents, deck_seed=k, button=k % n)
        acpc = replay(h)
        if all(float(x).is_integer() for x in acpc):
            assert [int(x) for x in acpc] == h.payoffs, h.hand_id
            exact += 1
        else:
            # ACPC splits tied pots into fractions; PokerKit hands out whole odd chips, once per
            # split side pot. Same winners, and at most one chip per pot apart.
            pots = len({a.to_amount for a in h.actions if a.all_in}) + 1
            for a, b in zip(acpc, h.payoffs, strict=True):
                assert abs(a - b) < pots, (acpc, h.payoffs)
                assert (a > 0) == (b > 0) or abs(a) < pots, (acpc, h.payoffs)
    assert exact > 250

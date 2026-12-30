"""Play the river of finished hands again on other river cards, once per arm.

A match with reads on every street costs several seconds per hand, nearly all of it on the flop; the river
costs a tenth of that. So when only the river's play is in question, one match supplies the turns, and every
turn is finished on several new river cards by every arm (:data:`ARMS`). All start from the same ranges, cards and random numbers, so they differ in nothing but the river
(docs/phase12-low-variance-compare.md). For tests against bots only.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

from apai.agents.offset_gto import OffsetGtoAgent
from apai.core.types import Action, ActionKind, HandHistory, Observation, Street
from apai.env.table import Table, TableConfig
from apai.eval.card_tables import CARDS
from apai.eval.luck import stacked_deck

# what an arm changes in the settings of the match
ARMS: dict[str, dict[str, Any]] = {
    "live": {},
    "gto": {"offset_streets": (Street.FLOP, Street.TURN)},  # no read on the river
    "guard": {"river_jam_guard": 0.9},  # the read, but no thin jams on its word
}


class TurnKeeper(OffsetGtoAgent):
    """The agent of the match. Before its river solve replaces the turn solve it notes both ranges for
    ``n_cards`` river cards drawn from those it has not seen."""

    def __init__(self, *args, n_cards: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.n_cards = n_cards
        self.kept: dict[str, tuple[str, str]] = {}

    def _new_hand(self, obs: Observation) -> None:
        self.kept = {}
        super()._new_hand(obs)

    def _ranges_from_previous_street(self, obs: Observation, board: list[str]) -> tuple[str, str] | None:
        ranges = super()._ranges_from_previous_street(obs, board)
        if obs.street is Street.RIVER and ranges is not None and self.tracker.targets() is not None:
            path = self._replay(obs, Street.TURN, self._solve)
            unseen = [c for c in CARDS if c not in (*obs.hole_cards, *board[:4])]
            order = random.Random("".join((*obs.hole_cards, *board[:4])))
            # two to spare: the opponent may hold some of them, which this agent cannot know
            for card in order.sample(unseen, min(self.n_cards + 2, len(unseen))):
                after = self._solve.ranges_after(path + (("card", card),), [*board[:4], card])
                if after is not None:
                    self.kept[card] = after
        return ranges


class RiverAgent(OffsetGtoAgent):
    """Plays a river from given ranges; it never saw the streets before."""

    ranges: tuple[str, str] | None = None

    def _ranges_from_previous_street(self, obs: Observation, board: list[str]) -> tuple[str, str] | None:
        return self.ranges


class _Resumed:
    """The recorded actions up to the river, then ``agent``."""

    def __init__(self, agent: Any, todo: list[Action]) -> None:
        self.name, self.agent, self.todo = agent.name, agent, todo

    def act(self, obs: Observation) -> Action:
        n = sum(a.kind not in (ActionKind.POST_SB, ActionKind.POST_BB) for a in obs.actions)
        return self.todo[n] if n < len(self.todo) else self.agent.act(obs)


class RiverReplays:
    """``make(extra)`` builds the river agent of an arm: the settings of the match with ``extra``."""

    def __init__(
        self,
        keeper: TurnKeeper,
        bot: Any,
        make: Callable[[dict[str, Any]], RiverAgent],
        arms: Sequence[str] = ("live", "gto"),
    ) -> None:
        self.keeper, self.bot = keeper, bot
        self.arms = {name: make(ARMS[name]) for name in arms}

    def play(self, hist: HandHistory, seed: str) -> list[tuple[str, str, HandHistory]]:
        """(river card, arm, hand) for up to ``n_cards`` cards that nobody holds."""
        me = hist.players.index(self.keeper.name)
        cards = [c for c in self.keeper.kept if c not in hist.hole_cards[1 - me]][: self.keeper.n_cards]
        before = [
            Action(a.kind, a.to_amount if a.kind in (ActionKind.BET, ActionKind.RAISE) else None)
            for a in hist.actions
            if a.street is not Street.RIVER and a.kind not in (ActionKind.POST_SB, ActionKind.POST_BB)
        ]
        out = []
        for card in cards:
            deck = stacked_deck(hist.hole_cards, hist.button, [*hist.board[:4], card])
            for arm, agent in self.arms.items():
                agent.ranges = self.keeper.kept[card]
                for x in (agent, self.bot):
                    x.rng.seed(f"{seed}/{card}/{x.name}")
                seats = [_Resumed(agent if s == me else self.bot, before) for s in (0, 1)]
                table = Table(TableConfig(n_players=2, starting_stack=hist.starting_stacks[0]))
                out.append((card, arm, table.play_hand(seats, button=hist.button, deck=deck)))
        self.keeper.kept = {}
        return out

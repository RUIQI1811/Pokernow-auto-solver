"""Match runner with duplicate dealing.

For every deck seed the same cards are dealt n times (n = players) and the
agents rotate one seat each time, so every agent plays every seat with the
same cards. Card luck then cancels across the rotation and far fewer hands
are needed to tell two strategies apart.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from apai.core.types import HandHistory
from apai.env.table import Agent, Table, TableConfig
from apai.eval.metrics import Summary, summarize


@dataclass
class MatchResult:
    config: TableConfig
    names: list[str]
    results: dict[str, list[int]]  # chips per hand, in play order
    block_size: int
    seconds: float
    hands: int = 0
    summaries: dict[str, Summary] = field(default_factory=dict)

    def table(self) -> str:
        rows = [f"{'agent':<14}{'bb/100':>9}{'95% CI':>20}{'std/100':>10}{'maxDD bb':>10}"]
        for name in sorted(self.names, key=lambda k: -self.summaries[k].bb_per_100):
            s = self.summaries[name]
            lo, hi = s.interval
            rows.append(
                f"{name:<14}{s.bb_per_100:>9.1f}{f'[{lo:.1f}, {hi:.1f}]':>20}"
                f"{s.std_bb_per_100:>10.1f}{s.max_drawdown_bb:>10.1f}"
            )
        rows.append(
            f"{self.hands} hands in {self.seconds:.1f}s ({self.hands / max(self.seconds, 1e-9):.0f} hands/s)"
        )
        return "\n".join(rows)


def run_match(
    agents: Sequence[Agent],
    config: TableConfig,
    n_decks: int,
    seed: int = 0,
    duplicate: bool = True,
    on_hand: Callable[[HandHistory], None] | None = None,
    start_deck: int = 0,
    hand_seeds: bool = False,
) -> MatchResult:
    """Play ``n_decks`` decks. With ``duplicate`` each deck is replayed in all n seat rotations.

    ``start_deck``: skip the first decks (to resume a stopped match on the same cards).
    ``hand_seeds``: before every hand, reseed each agent's ``rng`` from (seed, deck, rotation,
    name). Two arms that differ in one agent then draw the same random numbers in every hand
    instead of drifting apart after their first different decision, which keeps paired
    comparisons tight; a resumed match also replays exactly."""
    n = config.n_players
    if len(agents) != n:
        raise ValueError(f"need {n} agents")
    names = [a.name for a in agents]
    if len(set(names)) != n:
        raise ValueError("agent names must be unique")
    if duplicate and config.stack_mode != "reset":
        raise ValueError("duplicate matches need stack_mode='reset' so every rotation starts equal")

    table = Table(config)
    results: dict[str, list[int]] = {name: [] for name in names}
    rotations = n if duplicate else 1
    start = time.perf_counter()
    for d in range(start_deck, n_decks):
        deck_seed = seed * 1_000_003 + d
        for r in range(rotations):
            # agent j sits in seat (j + r) % n; button stays on seat (d % n) for the whole block
            seating = [None] * n
            for j, agent in enumerate(agents):
                seating[(j + r) % n] = agent
            button = d % n if duplicate else None
            if hand_seeds:
                for agent in agents:
                    rng = getattr(agent, "rng", None)
                    if rng is not None:
                        rng.seed(f"{seed}/{d}/{r}/{agent.name}")
            hist = table.play_hand(seating, deck_seed=deck_seed, button=button)
            for seat, agent in enumerate(seating):
                results[agent.name].append(hist.payoffs[seat])
            if on_hand:
                on_hand(hist)
    seconds = time.perf_counter() - start
    out = MatchResult(
        config,
        names,
        results,
        block_size=rotations,
        seconds=seconds,
        hands=(n_decks - start_deck) * rotations,
    )
    out.summaries = {name: summarize(results[name], config.big_blind, rotations) for name in names}
    return out

"""The current benchmark (offset GTO + beyond-tree handling) for live tables."""

from __future__ import annotations

from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker
from apai.core.types import HandHistory, Observation, Street


class BenchmarkAgent:
    """Benchmark settings: trust 0.3, refresh 200, later_cards 0, flop base 20 / re-solve 30.

    The read is kept per opponent name and starts over when the opponent changes.
    """

    def __init__(self, client, flop_library=None, refresh: int = 200) -> None:
        self.client, self.flop_library, self.refresh = client, flop_library, refresh
        self.agent: OffsetGtoAgent | None = None
        self.opponent: str | None = None

    def act(self, obs: Observation):
        if len(obs.players) != 2:
            raise ValueError("heads-up only for now")
        opp = obs.players[1 - obs.seat].name
        if self.agent is None or opp != self.opponent:
            self.opponent = opp
            self.agent = OffsetGtoAgent(
                self.client,
                ReadTracker(opp, refresh=self.refresh),
                trust=0.3,
                later_cards=0,
                base_iterations={Street.FLOP: 20},
                resolve_iterations={Street.FLOP: 30},
                flop_library=self.flop_library,
                name="apai",
            )
        return self.agent.act(obs)

    def observe(self, hist: HandHistory) -> None:
        if self.agent is not None and self.opponent in hist.players:
            self.agent.tracker.observe(hist)

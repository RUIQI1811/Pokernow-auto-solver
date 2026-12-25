"""Rule-based baseline opponents, one per reference player type.

Each archetype is a handful of parameters (preflop ranges as "top x% of
combos", postflop equity thresholds, bluff frequency, bet size). They serve
as the fixed-rule strategy in the three-way comparison and as known
opponents for testing opponent models: their true parameters are known, so
we can check whether a model recovers them from public hand histories.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass

from apai.agents.hand_strength import equity, preflop_percentile
from apai.core.types import Action, ActionKind, Observation, Street


@dataclass(frozen=True)
class Archetype:
    name: str
    # preflop, as fractions of the 1326 combos ranked by strength
    open_raise: float  # open-raise range when nobody has raised
    limp: float  # extra range that limps when unopened (0 = never limps)
    call_raise: float  # range that continues (calls or 3-bets) facing one raise
    three_bet: float  # 3-bet range
    call_3bet: float  # range that continues facing a 3-bet or more
    four_bet: float  # 4-bet range
    # postflop
    value_equity: float  # bet/raise for value above this equity
    raise_equity: float  # raise a bet above this equity
    looseness: float  # call when equity + looseness >= pot odds
    bluff: float  # probability of betting with weak hands when checked to
    bet_fraction: float  # bet size as a fraction of the pot
    # v2 behaviour (defaults reproduce the original bots exactly)
    ref_players: int = 0  # >0: preflop fractions are for this table size and widen at smaller tables
    fold_pressure: float = 1.0  # call a bet only when equity + looseness >= pot odds * fold_pressure

    def preflop(self, field: str, n_players: int) -> float:
        """Preflop range fraction adjusted to the table size.

        With fewer opponents the chance that nobody holds a better hand grows, so
        ranges widen: the top f at a ``ref_players`` table becomes the top
        1 - (1 - f) ** ((ref / n) ** 1.5) at an n-player table (6-max top 17% is
        about top 62% heads-up). The 1.5 power was set by hand so heads-up VPIP
        lands near typical heads-up values; it is a modelling choice, not theory.
        """
        f = getattr(self, field)
        if self.ref_players <= 0 or n_players >= self.ref_players:
            return f
        return 1 - (1 - f) ** ((self.ref_players / n_players) ** 1.5)


ARCHETYPES: dict[str, Archetype] = {
    a.name: a
    for a in [
        Archetype("nit", 0.08, 0.0, 0.07, 0.025, 0.03, 0.015, 0.66, 0.85, -0.05, 0.03, 0.6),
        Archetype("tag", 0.17, 0.0, 0.14, 0.06, 0.06, 0.03, 0.58, 0.76, 0.0, 0.10, 0.66),
        Archetype("lag", 0.27, 0.0, 0.24, 0.10, 0.11, 0.05, 0.52, 0.70, 0.04, 0.22, 0.75),
        Archetype("station", 0.05, 0.40, 0.45, 0.02, 0.30, 0.01, 0.66, 0.90, 0.22, 0.03, 0.5),
        Archetype("maniac", 0.45, 0.15, 0.55, 0.20, 0.40, 0.10, 0.42, 0.58, 0.10, 0.45, 1.0),
        Archetype("passive", 0.05, 0.12, 0.15, 0.015, 0.05, 0.01, 0.70, 0.90, 0.02, 0.02, 0.5),
    ]
}
# v2: ranges follow the table size and players fold to bets. Fold pressure was tuned so that
# heads-up Fold to C-Bet lands near common tracker values for each style (see docs/phase4).
_FOLD_PRESSURE = {"nit": 1.7, "tag": 1.4, "lag": 1.3, "station": 1.7, "maniac": 1.3, "passive": 1.7}
for _name, _p in _FOLD_PRESSURE.items():
    ARCHETYPES[f"{_name}_v2"] = dataclasses.replace(
        ARCHETYPES[_name], name=f"{_name}_v2", ref_players=6, fold_pressure=_p
    )
ARCHETYPES["tight_passive"] = ARCHETYPES["passive"]
ARCHETYPES["calling_station"] = ARCHETYPES["station"]


class RuleAgent:
    def __init__(
        self, archetype: str | Archetype, name: str | None = None, seed: int = 0, samples: int = 150
    ):
        self.style = ARCHETYPES[archetype] if isinstance(archetype, str) else archetype
        self.name = name or self.style.name
        self.rng = random.Random(seed)
        self.samples = samples
        # when set, every postflop bet draws its pot fraction from here (stress test of odd sizes)
        self.bet_sizes: list[float] | None = None

    # ------------------------------------------------------------------ api
    def act(self, obs: Observation) -> Action:
        if obs.street is Street.PREFLOP:
            return self._preflop(obs)
        return self._postflop(obs)

    # -------------------------------------------------------------- helpers
    def _raise_to(self, obs: Observation, target: float) -> Action:
        legal = obs.legal
        if legal.min_raise_to is None:
            return Action.call()
        to = int(round(target))
        if to >= 0.45 * (obs.me.stack + obs.me.street_bet):  # committing anyway: shove
            to = legal.max_raise_to
        to = max(legal.min_raise_to, min(to, legal.max_raise_to))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)

    def _fold_or_check(self, obs: Observation) -> Action:
        return Action.check() if obs.legal.can_check else Action.fold()

    # -------------------------------------------------------------- preflop
    def _preflop(self, obs: Observation) -> Action:
        style, bb = self.style, obs.big_blind
        s = _Ranges(style, len(obs.players))
        p = preflop_percentile(*obs.hole_cards)
        pre = [a for a in obs.actions if a.street is Street.PREFLOP]
        raises = [a for a in pre if a.kind is ActionKind.RAISE]
        top = max(pl.street_bet for pl in obs.players)
        if not raises:
            limpers = sum(1 for a in pre if a.kind is ActionKind.CALL)
            if p <= s.open_raise:
                return self._raise_to(obs, bb * (2.5 + limpers))
            if p <= s.open_raise + s.limp or (obs.legal.can_check and p <= s.open_raise + s.limp + 0.3):
                return Action.call()
            return self._fold_or_check(obs)
        if len(raises) == 1:
            if p <= s.three_bet:
                return self._raise_to(obs, top * 3.2)
            if p <= s.call_raise:
                return Action.call()
            return self._fold_or_check(obs)
        if p <= s.four_bet:
            return self._raise_to(obs, top * 2.3)
        if p <= s.call_3bet:
            return Action.call()
        return self._fold_or_check(obs)

    # ------------------------------------------------------------- postflop
    def _postflop(self, obs: Observation) -> Action:
        s, legal = self.style, obs.legal
        opponents = len(obs.active_opponents)
        eq = equity(obs.hole_cards, obs.board, opponents, self.samples, self.rng)
        pot = obs.pot
        top = max(pl.street_bet for pl in obs.players)
        if not legal.facing_bet or legal.call_amount == 0:
            if eq >= s.value_equity or self.rng.random() < s.bluff:
                fraction = self.rng.choice(self.bet_sizes) if self.bet_sizes else s.bet_fraction
                return self._raise_to(obs, top + fraction * pot)
            return Action.check()
        pot_odds = legal.call_amount / (pot + legal.call_amount)
        if eq >= s.raise_equity:
            return self._raise_to(obs, top * 2.5 + (pot - sum(pl.street_bet for pl in obs.players)) * 0.3)
        if eq + s.looseness >= pot_odds * s.fold_pressure:
            return Action.call()
        return Action.fold()


class _Ranges:
    """Preflop fractions of an archetype at a given table size."""

    def __init__(self, style: Archetype, n_players: int):
        for f in ("open_raise", "limp", "call_raise", "three_bet", "call_3bet", "four_bet"):
            setattr(self, f, style.preflop(f, n_players))

"""Heads-up offset GTO: the GTO agent, re-solved against a read on its opponent.

Every street starts like :class:`~apai.agents.gto_hu.HeadsUpGtoAgent` (a GTO solve of the
real spot). When there is a read on the opponent, the agent then locks the opponent's
decisions in that solve to the read (:mod:`apai.solvers.locking`) and re-solves only
itself, with GTOpen's trust dial (restricted Nash response) as the safety margin: at
trust p the opponent plays the read with probability p and otherwise best-responds.

The read comes only from the public hand histories of the current match
(:class:`ReadTracker`, fed by ``run_match(on_hand=...)``), refreshed every ``refresh``
hands, so the strategy follows what it has seen: GTO first, then offset as evidence
comes in. Nothing hidden is used: not the opponent's cards, not his internal strategy.

What gets locked, per street solve:

* flop: the opponent's flop decisions (later streets are re-solved anyway);
* turn: his turn decisions and his river decisions on ``later_cards`` river cards (0: none);
* river: all his decisions.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.core.types import ActionKind, HandHistory, Observation, Street
from apai.features.decisions import AGGRESSIVE
from apai.features.roles import RoleCounts, base_situation, role_table
from apai.modeling.role_profile import estimate
from apai.solvers.gtopen import GTOpenClient, GTOpenError
from apai.solvers.locking import Bounds, Targets, apply_locks, villain_nodes
from apai.solvers.postflop import StreetSolve
from apai.solvers.preflop_read import read_ranges

# streets whose decisions are locked in a solve that starts on this street
_LOCK_STREETS = {
    Street.FLOP: {"flop"},
    Street.TURN: {"turn", "river"},
    Street.RIVER: {"river"},
}


def _merged(street: str, role: str, sit: str) -> tuple[str, str, str]:
    """The all-streets cell a (street, role, situation) cell falls back to. A size-split
    situation (``facing_raise@75``) keeps its size: it falls back to the same size only."""
    base, _, size = sit.partition("@")
    base = "facing_bet" if base.startswith("facing") else base
    return ("postflop", role, f"{base}@{size}" if size else base)


def add_counts(cells: dict[tuple, RoleCounts], table: dict[tuple, RoleCounts]) -> None:
    """Add one player's ``role_table`` counts to ``cells``, with the all-streets cells. A
    size-split cell also counts toward its unsized cells (all sizes together), which give
    the starting point of a sized read (see :func:`targets_from_counts`). Preflop cells are
    kept as they are (no all-streets cell), for the preflop read."""
    for (street, role, sit), c in table.items():
        if street == "preflop":
            tgt = cells[(street, role, sit)]
            for i, x in enumerate(c.counts):
                tgt.counts[i] += x
            continue
        keys = [(street, role, sit), _merged(street, role, sit)]
        if "@" in sit:
            base = base_situation(sit)
            keys += [(street, role, base), _merged(street, role, base)]
        for key in keys:
            tgt = cells[key]
            for i, x in enumerate(c.counts):
                tgt.counts[i] += x


def _read_cell(cells, street, role, sit, min_chances):
    for key in ((street, role, sit), _merged(street, role, sit)):
        c = cells.get(key)
        if c is not None and c.n >= min_chances:
            return c
    return None


def _sized_estimate(cells, street, role, sit, min_chances, strength, size_prior, level=0.95):
    """Read of a size-split cell. Without ``size_prior``: the sized cell's own counts, with
    ``min_chances`` (else None). With it: start from the read over all sizes (as without size
    buckets) and move toward this size's own counts, the all-sizes read weighing as
    ``size_prior`` chances; no sized evidence yet = the all-sizes read."""
    base = base_situation(sit)
    if size_prior and "@" in sit:
        parent = _read_cell(cells, street, role, base, min_chances)
        if parent is not None:
            prior = np.array(estimate(parent, base, strength=strength).probs)
            own = _read_cell(cells, street, role, sit, min_chances) or cells.get(
                _merged(street, role, sit), RoleCounts()
            )
            return estimate(own, base, prior_mean=prior, strength=size_prior, level=level)
    c = _read_cell(cells, street, role, sit, min_chances)
    return None if c is None else estimate(c, base, strength=strength, level=level)


def targets_from_counts(
    cells: dict[tuple, RoleCounts], min_chances: int = 20, strength: float = 5.0, size_prior: float = 0.0
) -> Targets:
    """Read per cell: the street's own cell if it has ``min_chances``, else the all-streets
    cell, else None (no read: the opponent stays at the solved strategy there).
    ``size_prior``: for size-split cells, see :func:`_sized_estimate`."""

    def targets(street: str, role: str, sit: str):
        e = _sized_estimate(cells, street, role, sit, min_chances, strength, size_prior)
        return None if e is None else np.array(e.probs)

    return targets


def bounds_from_counts(
    cells: dict[tuple, RoleCounts],
    min_chances: int = 20,
    strength: float = 5.0,
    level: float = 0.95,
    size_prior: float = 0.0,
) -> Bounds:
    """Confidence box per cell (Beta marginals at ``level``), from the same read as
    :func:`targets_from_counts` would use."""

    def bounds(street: str, role: str, sit: str):
        e = _sized_estimate(cells, street, role, sit, min_chances, strength, size_prior, level)
        if e is None:
            return None
        iv = np.array(e.intervals)
        return iv[:, 0], iv[:, 1]

    return bounds


class ReadTracker:
    """A read on one opponent from the public histories of the hands seen so far."""

    def __init__(
        self,
        opponent: str,
        refresh: int = 200,
        min_chances: int = 20,
        strength: float = 5.0,
        first_read: int | None = None,
        by_size: bool = False,
        size_prior: float = 0.0,
    ):
        """``first_read``: also refresh every ``first_read`` hands until ``refresh`` hands
        (e.g. 50: reads at 50, 100, 150, 200, then every 200). None: every ``refresh``.
        ``by_size``: keep the read facing a bet per size faced (1/2, 3/4, pot, bigger), so a
        fold rate seen against small bets is never applied to a jam.
        ``size_prior``: with ``by_size``, a size with little data starts from the read over all
        sizes, which weighs as this many chances (0: no read until the size has its own)."""
        self.opponent = opponent
        self.refresh = refresh
        self.first_read = first_read
        self.min_chances = min_chances
        self.strength = strength
        self.by_size = by_size
        self.size_prior = size_prior
        self.hands = 0
        self.version = 0  # number of refreshes so far; 0 = no read yet
        self.read_hands = 0  # hands behind the current read
        self._pending: dict[tuple, RoleCounts] = defaultdict(RoleCounts)
        self._cells: dict[tuple, RoleCounts] = {}

    def observe(self, hist: HandHistory) -> None:
        table = role_table([hist.public_view()], by_size=self.by_size).get(self.opponent)
        if table:
            add_counts(self._pending, table)
        self.hands += 1
        early = self.first_read and self.hands < self.refresh and self.hands % self.first_read == 0
        if self.hands % self.refresh == 0 or early:
            self._cells = {k: RoleCounts(list(v.counts)) for k, v in self._pending.items()}
            self.version += 1
            self.read_hands = self.hands

    def targets(self) -> Targets | None:
        if not self._cells:
            return None
        return targets_from_counts(self._cells, self.min_chances, self.strength, self.size_prior)

    def preflop_targets(self):
        """Read per preflop situation (``open``, ``bb_option``, ``vs_open``, ``vs_3bet``):
        fold / passive / aggressive shares once the situation has ``min_chances``, else None."""
        if not self._cells:
            return None
        cells, n, strength = self._cells, self.min_chances, self.strength

        def targets(sit: str):
            c = cells.get(("preflop", "preflop", sit))
            return None if c is None or c.n < n else np.array(estimate(c, sit, strength=strength).probs)

        return targets

    def unbet_aggression(self) -> float | None:
        """Share of his postflop chances to bet into an unbet pot (``no_bet``, ``donk``,
        ``probe``, all streets and roles) that he took, from the current read; None until
        those chances add up to ``min_chances``."""
        chances = bets = 0
        for (street, _, sit), c in self._cells.items():
            if street == "postflop" and sit in UNBET:
                chances += c.n
                bets += c.counts[AGGRESSIVE]
        return bets / chances if chances >= self.min_chances else None

    def bounds(self, level: float = 0.95) -> Bounds | None:
        if not self._cells:
            return None
        return bounds_from_counts(self._cells, self.min_chances, self.strength, level, self.size_prior)

    def state(self) -> dict:
        """Everything needed to continue from here (for checkpoints)."""
        return {
            "hands": self.hands,
            "version": self.version,
            "read_hands": self.read_hands,
            "pending": {"/".join(k): list(v.counts) for k, v in self._pending.items()},
            "cells": {"/".join(k): list(v.counts) for k, v in self._cells.items()},
        }

    def restore(self, state: dict) -> None:
        self.hands, self.version = state["hands"], state["version"]
        self.read_hands = state.get("read_hands", (self.hands // self.refresh) * self.refresh)
        self._pending = defaultdict(RoleCounts)
        for k, v in state["pending"].items():
            self._pending[tuple(k.split("/"))] = RoleCounts(list(v))
        self._cells = {tuple(k.split("/")): RoleCounts(list(v)) for k, v in state["cells"].items()}

    def summary(self) -> dict[str, list[int]]:
        return {"/".join(k): list(v.counts) for k, v in sorted(self._cells.items())}


UNBET = ("no_bet", "donk", "probe")


def aggr_limits(spec: str) -> tuple[float, float] | None:
    """Parse "0.65,0.75" into (0.65, 0.75); "" or "off" into None (no limit)."""
    if not spec or spec == "off":
        return None
    low, high = (float(x) for x in spec.split(","))
    if not 0 <= low < high <= 1:
        raise ValueError(f"need 0 <= LOW < HIGH <= 1, got {spec}")
    return low, high


def pf_read_weight(aggression: float | None, limits: tuple[float, float] | None) -> float:
    """How much of the preflop read range a flop solve uses (1 = all of it, 0 = the GTO range),
    given the opponent's unbet postflop aggression (:meth:`ReadTracker.unbet_aggression`).

    ``limits`` = (low, high): full read range up to ``low``, the GTO range from ``high`` on,
    linear in between; None (or no aggression read yet) = always the full read range.
    Against the maniac bot, who bets ~80% of his chances, the read range lost 118 bb/100
    (docs/phase6-preflop-range.md, "Maniac"): a strength-ordered range is the wrong shape for a
    player whose bets are mostly not about strength."""
    if limits is None or aggression is None:
        return 1.0
    low, high = limits
    if aggression <= low:
        return 1.0
    if aggression >= high:
        return 0.0
    return (high - aggression) / (high - low)


def ramped_trust(
    trust: float,
    read_hands: int,
    ramp: int | None,
    trust_max: float | None = None,
    max_hands: int | None = None,
) -> float:
    """Trust in a read from ``read_hands`` hands.

    Up to ``ramp`` hands it climbs linearly from 0 to ``trust`` (no ramp: ``trust`` at
    once). With ``trust_max`` / ``max_hands`` it keeps climbing linearly from ``trust`` at
    ``ramp`` hands to ``trust_max`` at ``max_hands`` hands, and stays there."""
    t = trust * min(1.0, read_hands / ramp) if ramp else trust
    if trust_max is not None and max_hands and read_hands > (ramp or 0):
        start = ramp or 0
        frac = min(1.0, (read_hands - start) / max(1, max_hands - start))
        t = trust + (trust_max - trust) * frac
    return t


class OffsetGtoAgent(HeadsUpGtoAgent):
    def __init__(
        self,
        client: GTOpenClient,
        tracker: ReadTracker,
        trust: float = 0.5,
        name: str = "offset",
        offset_streets: tuple[Street, ...] = (Street.FLOP, Street.TURN, Street.RIVER),
        later_cards: int | None = 0,
        base_iterations: dict[Street, int] | None = None,
        resolve_iterations: dict[Street, int] | None = None,
        trust_ramp: int | None = None,
        ci_level: float | None = None,
        trust_max: float | None = None,
        trust_max_hands: int | None = None,
        pf_reads: bool = False,
        pf_reads_aggr: tuple[float, float] | None = None,
        relative_reads: bool = False,
        **kwargs,
    ) -> None:
        """``offset_streets``: streets that get the lock and re-solve (leaving the flop out
        keeps the precomputed flop library in use). ``later_cards``: in a turn solve, lock
        the river decisions on this many river cards (None: all; each card costs a walk).

        ``base_iterations``: iterations of the plain solve that comes before the lock, per
        street (default: the GTO agent's). The ``fit`` locks only need its per-hand EVs to
        pick which hands move, so it can be rougher than a solve that is played.
        ``resolve_iterations``: iterations of the re-solve with the lock, per street
        (default: the GTO agent's). It starts from the plain solve's regrets.
        ``trust_ramp``: a read from fewer hands than this gets proportionally less trust
        (``trust * read_hands / trust_ramp``); None: full ``trust`` from the first read.
        ``trust_max`` / ``trust_max_hands``: past the ramp, trust keeps rising linearly to
        ``trust_max`` at ``trust_max_hands`` hands behind the read (see :func:`ramped_trust`).
        ``ci_level``: lock each villain node only as far as the read's confidence box at this
        level demands (the box point nearest the solved strategy; see
        :func:`~apai.solvers.locking.apply_locks`); None: lock to the read itself.
        ``pf_reads``: in a flop solve with a read, give the opponent the preflop range his own
        preflop read implies instead of the GTO one (:mod:`apai.solvers.preflop_read`), so the
        postflop locks are fitted onto the range he really brings to the flop.
        ``pf_reads_aggr``: (low, high) limits on his unbet postflop aggression: above ``low``
        the read range is blended back toward the GTO one, from ``high`` on it is not used
        (see :func:`pf_read_weight`); None: the read range whatever his aggression.
        ``relative_reads``: apply the read as a change from each node's solved shares, so a
        villain who folds less than equilibrium still folds more to big bets than to small
        ones (see :func:`~apai.solvers.locking.relative_targets`)."""
        super().__init__(client, name=name, **kwargs)
        self.tracker = tracker
        self.trust = trust
        self.offset_streets = set(offset_streets)
        self.later_cards = later_cards
        self.trust_ramp = trust_ramp
        self.ci_level = ci_level
        self.trust_max, self.trust_max_hands = trust_max, trust_max_hands
        self.pf_reads = pf_reads
        self.pf_reads_aggr = pf_reads_aggr
        self._pf_targets = None  # preflop read for the flop solve being started
        self._pf_weight = 1.0  # share of that read in the range (pf_read_weight)
        self.relative_reads = relative_reads
        self.base_iterations = {**self.iterations, **(base_iterations or {})}
        self.resolve_iterations = {**self.iterations, **(resolve_iterations or {})}
        self._library = self.flop_library

    def effective_trust(self) -> float:
        return ramped_trust(
            self.trust, self.tracker.read_hands, self.trust_ramp, self.trust_max, self.trust_max_hands
        )

    def _start_street(self, obs: Observation) -> bool:
        targets = self.tracker.targets() if obs.street in self.offset_streets else None
        if targets is None:
            return super()._start_street(obs)
        try:
            return self._offset_street(obs, targets)
        except GTOpenError:
            # e.g. "tree too large" for a live flop solve: play this street as plain GTO
            self.stats["offset_errors"] += 1
            return super()._start_street(obs)

    def _flop_ranges(self, obs: Observation, pf_path: tuple[int, ...], node) -> tuple[str, str]:
        if self._pf_targets is not None:
            villain = next(p for p in obs.players if p.seat != obs.seat)
            ranges = read_ranges(
                self._pf, pf_path, self._pos(obs, villain.seat), self._pf_targets, weight=self._pf_weight
            )
            if ranges is not None:
                self.stats["pf_read_ranges"] += 1
                return ranges
        return super()._flop_ranges(obs, pf_path, node)

    def _offset_street(self, obs: Observation, targets: Targets) -> bool:
        # a stored flop cannot be locked: solve the flop live once there is a read
        self.flop_library = None
        played = self.iterations
        self.iterations = self.base_iterations
        if self.pf_reads and obs.street is Street.FLOP:
            self._pf_weight = pf_read_weight(self.tracker.unbet_aggression(), self.pf_reads_aggr)
            if self._pf_weight <= 0:
                self.stats["pf_read_off"] += 1
            else:
                if self._pf_weight < 1:
                    self.stats["pf_read_blended"] += 1
                self._pf_targets = self.tracker.preflop_targets()
        try:
            if not super()._start_street(obs):
                return False
        finally:
            self.flop_library = self._library
            self.iterations = played
            self._pf_targets = None
            self._pf_weight = 1.0
        if not isinstance(self._solve, StreetSolve):
            return True
        t = time.monotonic()
        me = self._player(obs, obs.seat)
        nodes = villain_nodes(
            self.client,
            1 - me,
            self._preflop_aggressor(obs),
            pot=self._solve.spot.starting_pot if getattr(self.tracker, "by_size", False) else None,
            max_cards=self.later_cards,
            # later_cards=0: lock this street only (the next street re-solves with its own lock)
            streets={obs.street.value} if self.later_cards == 0 else _LOCK_STREETS[obs.street],
        )
        bounds = self.tracker.bounds(self.ci_level) if self.ci_level else None
        rep = apply_locks(self.client, nodes, targets, check=0, bounds=bounds, relative=self.relative_reads)
        self.stats["offset_gated_nodes"] += getattr(rep, "gated", 0)
        if rep.locked:
            # a new spot starts with the dial unset, so the plain GTO solve above ran without it
            trust = self.effective_trust()
            self.client._call("POST", "/api/trust", {"trust": None if trust >= 1 else trust})
            self.client.solve(
                max_iterations=self.resolve_iterations[obs.street],
                target_exploit_pct=self.target_exploit_pct,
            )
            self._solve._cache.clear()
            self.stats[f"offset_{obs.street.value}"] += 1
            self.stats["offset_locked_nodes"] += rep.locked
        self.stats[f"offset_seconds_{obs.street.value}"] += time.monotonic() - t
        return True

    def _preflop_aggressor(self, obs: Observation) -> int | None:
        last = None
        for rec in obs.actions:
            if rec.street is Street.PREFLOP and rec.kind in (ActionKind.RAISE, ActionKind.BET):
                last = rec.seat
        return None if last is None else self._player(obs, last)

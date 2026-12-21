"""GTO agent for 3-9 player tables (6-max first), backed by GTOpen.

Step 1 of the 6-max plan (docs/phase7-six-max.md): plain GTO, no reads.

* Preflop: a solved ring game (``LazyPreflop``, solved once and loaded from GTOpen's
  save), looked up by position and hand class. Observed actions map to the nearest tree
  action, exactly as heads-up.
* Two players see the flop: the tree exports both ranges at that point, and the flop,
  turn and river are solved live as in the heads-up agent (no flop library: the existing
  libraries hold blind-versus-blind ranges only).
* Three or more see the flop: a simple rule on the share of the pot we win against each
  opponent's preflop range (from the same tree), no bluffs. The multiway share and its
  results are reported separately so this rule can be replaced by a 3-way solve if it
  turns out to cost much.

Same visibility as every agent: own cards, the board, the public action.
"""

from __future__ import annotations

import time

from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.agents.hand_strength import FULL_DECK, class_combos, equity, multi_range_equity
from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker
from apai.core.types import Action, ActionKind, HandHistory, Observation, Street
from apai.solvers.gtopen import GTOpenClient
from apai.solvers.postflop import FLOP_TREE, TURN_RIVER_TREE, TreeShape
from apai.solvers.preflop import LazyPreflop

ALL_COMBOS = [(a + b, 1.0) for i, a in enumerate(FULL_DECK) for b in FULL_DECK[i + 1 :]]


def position_of(seat: int, button: int, n_players: int, positions: list[str]) -> str:
    """Seat -> position name for a 3+ player table (SB left of the button, then BB,
    then the first preflop actor)."""
    return positions[(seat - button - 3) % n_players]


class RingGtoAgent(HeadsUpGtoAgent):
    def __init__(
        self,
        client: GTOpenClient,
        preflop: LazyPreflop,
        name: str = "gto",
        seed: int = 0,
        flop_tree: TreeShape = FLOP_TREE,
        later_tree: TreeShape = TURN_RIVER_TREE,
        iterations: dict[Street, int] | None = None,
        target_exploit_pct: float = 0.5,
        beyond_tree: bool = True,
        pure_above: float | None = None,
        multiway_samples: int = 300,
        slow_seconds: float = 10.0,
    ) -> None:
        super().__init__(
            client,
            name=name,
            seed=seed,
            flop_tree=flop_tree,
            flop_library=None,
            later_tree=later_tree,
            iterations=iterations,
            target_exploit_pct=target_exploit_pct,
            beyond_tree=beyond_tree,
            pure_above=pure_above,
        )
        self._ring_setup(preflop, multiway_samples, slow_seconds)

    def _ring_setup(self, preflop: LazyPreflop, multiway_samples: int, slow_seconds: float) -> None:
        self.preflop = preflop
        self.positions = list(preflop.game.positions)
        self.multiway_samples = multiway_samples
        self.slow_seconds = slow_seconds
        self._flop_seats: list[int] | None = None  # seats that saw the flop
        self._ip_seat: int | None = None  # heads-up flop: the seat in position
        self._flop_reaches: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ api
    def act(self, obs: Observation) -> Action:
        t = time.monotonic()
        if obs.hand_id != self._hand_id:
            self._new_hand(obs)
        self.stats["decisions"] += 1
        self.stats[f"decisions_{obs.street.value}"] += 1
        self.last_mix = None
        action = None
        if not self._broken:
            if obs.street is Street.PREFLOP:
                action = self._preflop_action(obs)
            else:
                if self._flop_seats is None:
                    self._see_flop(obs)
                assert self._flop_seats is not None
                if len(self._flop_seats) == 2:
                    action = self._postflop_action(obs)
                else:
                    action = self._multiway_action(obs)
        if action is None:
            self._broken = True
            self.stats["fallback"] += 1
            self.stats[f"fallback_{obs.street.value}"] += 1
            action = self._fallback(obs)
        spent = time.monotonic() - t
        self.stats["decide_seconds"] += spent
        self.stats["decide_seconds_max"] = max(self.stats.get("decide_seconds_max", 0.0), spent)
        if spent > self.slow_seconds:
            self.stats["slow_decisions"] += 1
        return action

    # -------------------------------------------------------------- preflop
    def _new_hand(self, obs: Observation) -> None:
        self._hand_id = obs.hand_id
        self._solve = None
        self._solve_street = None
        self._broken = False
        self._flop_seats = None
        self._ip_seat = None
        self._flop_reaches = {}
        n = len(obs.players)
        if obs.street is not Street.PREFLOP or n != len(self.positions):
            # joined after the deal, or a table size this game was not solved for
            self._pf = None
            self.stats["wrong_table_size" if n != len(self.positions) else "joined_late"] += 1
            return
        self._pf = self.preflop  # type: ignore[assignment]
        me = obs.me.stack + obs.me.street_bet
        deepest = max(p.stack + p.street_bet for p in obs.players if p.seat != obs.seat)
        eff_bb = min(me, deepest) / obs.big_blind
        if abs(eff_bb / self.preflop.game.stack_bb - 1) > 0.25:
            self.stats["stack_mismatch"] += 1

    def _pos(self, obs: Observation, seat: int) -> str:  # type: ignore[override]
        return position_of(seat, obs.button, len(obs.players), self.positions)

    # ------------------------------------------------------------- postflop
    def _see_flop(self, obs: Observation) -> None:
        folded = {r.seat for r in obs.actions if r.street is Street.PREFLOP and r.kind is ActionKind.FOLD}
        seats = [p.seat for p in obs.players if p.seat not in folded]
        self._flop_seats = seats
        n = len(obs.players)
        # postflop order starts left of the button; the last of the two acts in position
        self._ip_seat = max(seats, key=lambda s: (s - obs.button - 1) % n)
        self.stats[f"flop_{min(len(seats), 4)}way"] += 1
        if self._pf is not None:
            path = self._pf_path(obs)
            node = None if path is None else self._pf.node(path)
            if node is not None:
                self._flop_reaches = node.reaches

    def _player(self, obs: Observation, seat: int) -> int:  # type: ignore[override]
        """Heads-up postflop: 0 = out of position, 1 = in position."""
        return 1 if seat == self._ip_seat else 0

    def _effective_stack(self, obs: Observation) -> int:
        live = [p for p in obs.players if not p.folded]
        return min(p.stack + p.street_bet for p in live)

    def _start_street(self, obs: Observation) -> bool:
        if obs.street is Street.FLOP:
            # the exported ranges must be for the same two positions, in the same order
            path = None if self._pf is None else self._pf_path(obs)
            node = None if path is None else self._pf.node(path)  # type: ignore[union-attr]
            if node is None or node.export is None:
                return False
            assert self._flop_seats is not None and self._ip_seat is not None
            oop_seat = next(s for s in self._flop_seats if s != self._ip_seat)
            if (node.export.get("oop_pos"), node.export.get("ip_pos")) != (
                self._pos(obs, oop_seat),
                self._pos(obs, self._ip_seat),
            ):
                self.stats["export_mismatch"] += 1
                return False
        return super()._start_street(obs)

    # ------------------------------------------------------------- multiway
    def _multiway_action(self, obs: Observation) -> Action | None:
        """Three or more saw the flop. Bet for value, call on pot odds (stricter with
        more players and after raises), never bluff."""
        ranges = []
        for p in obs.active_opponents:
            reach = self._flop_reaches.get(self._pos(obs, p.seat))
            ranges.append(class_combos(reach) if reach else ALL_COMBOS)
        eq = multi_range_equity(
            obs.hole_cards, obs.board, ranges, samples=self.multiway_samples, rng=self.rng
        )
        if eq is None:
            return None
        self.stats["multiway_decisions"] += 1
        self.stats[f"multiway_{obs.street.value}"] += 1
        n_opp = len(ranges)
        legal = obs.legal
        raises = sum(
            1
            for r in obs.actions
            if r.street is obs.street and r.kind in (ActionKind.BET, ActionKind.RAISE) and r.seat != obs.seat
        )
        if legal.call_amount > 0:
            odds = legal.call_amount / (obs.pot + legal.call_amount)
            if eq >= 0.7 and legal.min_raise_to is not None:
                return self._aggressive(obs, obs.me.street_bet + legal.call_amount + obs.pot, all_in=False)
            need = odds + 0.03 * (n_opp - 1) + 0.08 * max(raises - 1, 0)
            return Action.call() if eq >= need else Action.fold()
        if eq >= 0.5 and legal.min_raise_to is not None:
            return self._aggressive(obs, round(obs.pot * 2 / 3), all_in=False)
        return Action.check()

    def _fallback(self, obs: Observation) -> Action:
        n_opp = max(1, len(obs.active_opponents))
        eq = equity(obs.hole_cards, obs.board, n_opp, samples=200, rng=self.rng)
        legal = obs.legal
        if legal.call_amount > 0:
            if eq > 0.8 and legal.min_raise_to is not None:
                return self._aggressive(obs, legal.min_raise_to + obs.pot, all_in=False)
            return Action.call() if eq > legal.call_amount / (obs.pot + legal.call_amount) else Action.fold()
        if obs.street is Street.PREFLOP:
            # unopened or limped pot off the tree: raise strong hands, otherwise check/fold
            if eq > 0.3 + 0.05 * (5 - min(n_opp, 5)) and legal.min_raise_to is not None:
                return self._aggressive(obs, 3 * obs.big_blind, all_in=False)
            return Action.check() if legal.can_check else Action.fold()
        if eq > 0.65 and legal.min_raise_to is not None:
            return self._aggressive(obs, max(legal.min_raise_to, obs.pot // 2), all_in=False)
        return Action.check()


class RingOffsetGtoAgent(RingGtoAgent, OffsetGtoAgent):
    """Step 2 of the 6-max plan: :class:`RingGtoAgent` with a read on every opponent.

    One :class:`~apai.agents.offset_gto.ReadTracker` per opponent name, fed every hand at the
    table (:meth:`observe`). When two players see the flop, the heads-up offset machinery
    runs against the other one exactly as at a heads-up table: his read locks his postflop
    decisions, the trust dial bounds how far we lean on it, and with ``pf_reads`` his flop
    range comes from his own preflop read along the hand's preflop line. Preflop (our play)
    and multiway pots are unchanged from step 1.
    """

    def __init__(
        self,
        client: GTOpenClient,
        preflop: LazyPreflop,
        refresh: int = 200,
        first_read: int | None = None,
        multiway_samples: int = 300,
        slow_seconds: float = 10.0,
        tracker_factory=None,
        **kwargs,
    ) -> None:
        """``tracker_factory``: name -> ReadTracker, to share reads kept elsewhere (the live
        server keeps one per opponent name across tables); default: own trackers."""
        kwargs["flop_library"] = None
        self.refresh, self.first_read = refresh, first_read
        self.tracker_factory = tracker_factory
        self.reads: dict[str, ReadTracker] = {}
        OffsetGtoAgent.__init__(self, client, self._new_tracker(""), **kwargs)
        self._ring_setup(preflop, multiway_samples, slow_seconds)

    def _new_tracker(self, name: str) -> ReadTracker:
        return ReadTracker(name, refresh=self.refresh, first_read=self.first_read)

    def read_on(self, name: str) -> ReadTracker:
        if self.tracker_factory is not None and name:
            return self.tracker_factory(name)
        t = self.reads.get(name)
        if t is None:
            t = self.reads[name] = self._new_tracker(name)
        return t

    def observe(self, hist: HandHistory) -> None:
        """Count a finished hand toward every other player's read (public view only)."""
        for name in hist.players:
            if name != self.name:
                self.read_on(name).observe(hist)

    def _see_flop(self, obs: Observation) -> None:
        super()._see_flop(obs)
        assert self._flop_seats is not None
        if len(self._flop_seats) == 2:
            villain = next(s for s in self._flop_seats if s != obs.seat)
            self.tracker = self.read_on(obs.players[villain].name)

    def _flop_ranges(self, obs: Observation, pf_path: tuple[int, ...], node) -> tuple[str, str]:
        if self._pf_targets is not None and self._flop_seats is not None:
            from apai.solvers.preflop_read import read_ranges

            villain = next(s for s in self._flop_seats if s != obs.seat)
            ranges = read_ranges(
                self._pf, pf_path, self._pos(obs, villain), self._pf_targets, weight=self._pf_weight
            )
            if ranges is not None:
                self.stats["pf_read_ranges"] += 1
                return ranges
        return HeadsUpGtoAgent._flop_ranges(self, obs, pf_path, node)

    def reads_state(self) -> dict:
        return {name: t.state() for name, t in self.reads.items()}

    def restore_reads(self, state: dict) -> None:
        for name, st in state.items():
            self.read_on(name).restore(st)

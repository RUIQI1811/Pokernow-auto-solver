"""Heads-up baseline GTO agent backed by GTOpen.

* Preflop: a solved heads-up preflop game for the effective stack (bucketed
  to ``stack_bucket_bb``), looked up by hand class.
* Postflop: re-solve at the start of every street from the real pot and
  stacks. The flop uses the ranges exported from the preflop solution; the
  turn and river use both players' ranges narrowed by the previous street's
  solved strategy along the observed line.

The agent only uses what a player at the table can see: its own cards, the
board and the public action. Ranges come from the solver's strategy, never
from the opponent's cards.

When the observed line cannot be followed in the solved tree (for example an
opponent raise in a street tree without raises), the agent finishes the hand
with a simple pot-odds rule and counts it in ``stats["fallback"]``, so the
share of GTO decisions is always visible in experiment logs.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter

from apai.agents.hand_strength import equity, range_equity
from apai.core.types import Action, ActionKind, ActionRecord, Observation, Street
from apai.solvers.flop_library import FlopLibrary, LibraryStreet
from apai.solvers.gtopen import GTOpenClient, GTOpenError, PreflopGame
from apai.solvers.postflop import FLOP_TREE, TURN_RIVER_TREE, Path, StreetSolve, TreeShape
from apai.solvers.preflop import PreflopSolution
from apai.solvers.preflop import translate as pf_translate
from apai.solvers.ranges import class_index

# an opponent bet further than this ratio from every tree size is solved with its real size
EXACT_SIZE_RATIO = 1.25

_PREV = {Street.TURN: Street.FLOP, Street.RIVER: Street.TURN}


class HeadsUpGtoAgent:
    def __init__(
        self,
        client: GTOpenClient,
        name: str = "gto",
        seed: int = 0,
        stack_bucket_bb: float = 10.0,
        preflop_game: dict | None = None,
        flop_tree: TreeShape = FLOP_TREE,
        flop_library: FlopLibrary | None = None,
        later_tree: TreeShape = TURN_RIVER_TREE,
        iterations: dict[Street, int] | None = None,
        target_exploit_pct: float = 0.5,
        beyond_tree: bool = True,
        pure_above: float | None = None,
        exact_size: bool = False,
    ) -> None:
        """``pure_above``: when the solved strategy gives one action at least this share,
        play it for sure instead of drawing from the mix (None: always draw).
        ``exact_size``: on the turn and river, when the opponent opens the betting with a size
        far from the tree's, solve the street again with his real size as his bet size and
        answer from that, instead of reading it as the nearest tree size. Raises still map to
        the nearest size (docs/phase8-dynamic-size.md)."""
        self.client = client
        self.pure_above = pure_above
        # the last solved choice: [(kind, chips to or None, share)], and whether it was drawn
        self.last_mix: list[tuple[str, int | None, float]] | None = None
        self.last_pure = False
        self.name = name
        self.rng = random.Random(seed)
        self.stack_bucket_bb = stack_bucket_bb
        self.preflop_game = preflop_game or {}
        self.flop_tree = flop_tree
        self.flop_library = flop_library
        self.later_tree = later_tree
        self.iterations = {Street.FLOP: 60, Street.TURN: 200, Street.RIVER: 300, **(iterations or {})}
        self.target_exploit_pct = target_exploit_pct
        self.exact_size = exact_size
        self.beyond_tree = beyond_tree  # False: the old behaviour (rule fallback), for controls
        self.stats: Counter[str] = Counter()
        self._preflop: dict[float, PreflopSolution] = {}
        self._hand_id: str | None = None
        self._pf: PreflopSolution | None = None
        self._solve: StreetSolve | LibraryStreet | None = None
        self._solve_street: Street | None = None
        # (range_oop, range_ip) the current turn or river solve started from, and the
        # opponent's real bet size in it: (player, pot percent)
        self._later_ranges: tuple[str, str] | None = None
        self._real_bet: tuple[int, float] | None = None
        self._broken = False

    # ------------------------------------------------------------------ api
    def act(self, obs: Observation) -> Action:
        if len(obs.players) != 2:
            raise ValueError("HeadsUpGtoAgent plays heads-up only")
        if obs.hand_id != self._hand_id:
            self._new_hand(obs)
        self.stats["decisions"] += 1
        self.last_mix = None
        action = None
        if not self._broken:
            action = self._preflop_action(obs) if obs.street is Street.PREFLOP else self._postflop_action(obs)
        if action is None:
            self._broken = True
            self.stats["fallback"] += 1
            self.stats[f"fallback_{obs.street.value}"] += 1
            action = self._fallback(obs)
        return action

    # -------------------------------------------------------------- preflop
    def _new_hand(self, obs: Observation) -> None:
        self._hand_id = obs.hand_id
        self._solve = None
        self._solve_street = None
        self._broken = False
        bb = obs.big_blind
        start = min(p.stack + p.street_bet for p in obs.players) if obs.street is Street.PREFLOP else None
        if start is None:
            self._pf = None
            return
        stack_bb = max(self.stack_bucket_bb, round(start / bb / self.stack_bucket_bb) * self.stack_bucket_bb)
        if stack_bb not in self._preflop:
            t = time.monotonic()
            game = PreflopGame.heads_up(stack_bb, **self.preflop_game)
            self._preflop[stack_bb] = PreflopSolution.solve(self.client, game)
            self.stats["preflop_solves"] += 1
            self.stats["solve_seconds_preflop"] += time.monotonic() - t
        self._pf = self._preflop[stack_bb]

    def _pf_path(self, obs: Observation) -> tuple[int, ...] | None:
        assert self._pf is not None
        path: tuple[int, ...] = ()
        for rec in obs.actions:
            if rec.street is not Street.PREFLOP or rec.kind in (ActionKind.POST_SB, ActionKind.POST_BB):
                continue
            node = self._pf.node(path)
            if node is None or node.kind != "action" or node.actor_pos != self._pos(obs, rec.seat):
                return None
            i = pf_translate(node, rec.kind.value, rec.to_amount / obs.big_blind, rec.all_in)
            if i is None:
                return None
            path += (i,)
        return path

    @staticmethod
    def _pos(obs: Observation, seat: int) -> str:
        return "SB" if seat == obs.button else "BB"

    def _preflop_action(self, obs: Observation) -> Action | None:
        if self._pf is None:
            return None
        path = self._pf_path(obs)
        node = None if path is None else self._pf.node(path)
        if node is None or node.kind != "action" or node.actor_pos != self._pos(obs, obs.seat):
            return None
        probs = node.probs(class_index(*obs.hole_cards))
        labels = [
            (x.kind, None if x.kind in ("fold", "check", "call") else round(x.to_bb * obs.big_blind))
            for x in node.actions
        ]
        a = node.actions[self._choose(probs, labels)]
        self.stats["gto_preflop"] += 1
        if a.kind == "fold":
            return Action.check() if obs.legal.can_check else Action.fold()
        if a.kind in ("check", "call"):
            return self._passive(obs)
        return self._aggressive(obs, round(a.to_bb * obs.big_blind), all_in=a.kind == "jam")

    # ------------------------------------------------------------- postflop
    def _postflop_action(self, obs: Observation) -> Action | None:
        if self._solve_street is not obs.street:
            self._later_ranges = self._real_bet = None
            try:
                started = self._start_street(obs)
            except GTOpenError:
                # e.g. "tree too large" when free memory is low: play the hand out by rule
                self.stats["solve_errors"] += 1
                started = False
            if not started:
                return None
        if self.exact_size and not self._solve_real_bet(obs):
            return None
        assert self._solve is not None
        path = self._replay(obs, obs.street, self._solve)
        if path is None:
            return None
        node = self._solve.node(path)
        me = self._player(obs, obs.seat)
        if self.beyond_tree and node["node_type"] != "action" and obs.legal.call_amount > 0 and path:
            # the opponent raised where the tree has no raise (translated as a call, so the
            # tree's street is over): decide against his range that continued in the tree
            return self._beyond_tree(obs, path)
        if node["node_type"] != "action" or node["player"] != me:
            return None
        strat = self._solve.strategy(path, me, obs.hole_cards)
        if not strat:
            return None
        labels = []
        for j, act in enumerate(node["actions"]):
            k = act["kind"]
            amt = (
                None
                if k in ("fold", "check", "call")
                else round(self._solve.street_commit(path + (("action", j),), me))
            )
            labels.append((k, amt))
        i = self._choose(strat, labels)
        kind = node["actions"][i]["kind"]
        self.stats[f"gto_{obs.street.value}"] += 1
        if kind == "fold":
            return Action.check() if obs.legal.can_check else Action.fold()
        if kind in ("check", "call"):
            return self._passive(obs)
        child = path + (("action", i),)
        to = round(self._solve.street_commit(child, me))
        all_in = to >= (obs.me.stack + obs.me.street_bet)
        return self._aggressive(obs, to, all_in=all_in)

    def _start_street(self, obs: Observation) -> bool:
        board = list(obs.board)
        pot = obs.pot - sum(p.street_bet for p in obs.players)
        stack = self._effective_stack(obs)
        if obs.street is Street.FLOP:
            if self._pf is None:
                return False
            pf_path = self._pf_path(obs)
            node = None if pf_path is None else self._pf.node(pf_path)
            if node is None or node.export is None:
                return False
            if self.flop_library is not None:
                line = "-".join(map(str, pf_path))
                stored = self.flop_library.lookup(line, self._pf.game.stack_bb, board)
                if stored is not None:
                    stored.pot = pot
                    self._solve, self._solve_street = stored, obs.street
                    self.stats["flop_library_hits"] += 1
                    return True
                self.stats["flop_library_misses"] += 1
            ranges = self._flop_ranges(obs, pf_path, node)
            shape = self.flop_tree
        else:
            ranges = self._later_ranges or self._ranges_from_previous_street(obs, board)
            if ranges is None:
                return False
            self._later_ranges = ranges
            shape = self.later_tree
        t = time.monotonic()
        self._solve = StreetSolve.solve(
            self.client,
            board,
            ranges[0],
            ranges[1],
            pot,
            stack,
            shape,
            self.iterations[obs.street],
            self.target_exploit_pct,
            bets=None if self._real_bet is None else {self._real_bet[0]: [self._real_bet[1]]},
        )
        self._solve_street = obs.street
        self.stats[f"solves_{obs.street.value}"] += 1
        self.stats[f"solve_seconds_{obs.street.value}"] += time.monotonic() - t
        return True

    def _ranges_from_previous_street(self, obs: Observation, board: list[str]) -> tuple[str, str] | None:
        prev = self._solve
        if prev is None or self._solve_street is not _PREV[obs.street]:
            return None
        path = self._replay(obs, _PREV[obs.street], prev)
        if path is None:
            return None
        return prev.ranges_after(path + (("card", board[-1]),), board)

    def _off_tree_bet(self, obs: Observation) -> tuple[int, float] | None:
        """(player, pot percent) of the opponent's bet when he opened this street's betting
        with a size far from every size the solved tree gives him; None otherwise."""
        path: Path = ()
        for rec in obs.actions:
            if rec.street is not obs.street:
                continue
            node = self._solve.node(path)
            if node["node_type"] != "action":
                return None
            player = self._player(obs, rec.seat)
            if rec.kind is ActionKind.CHECK and node["player"] == player:
                path += (("action", self._solve.translate(path, "check", 0, False)),)
                continue
            if rec.kind is not ActionKind.BET or rec.all_in or rec.seat == obs.seat:
                return None
            if rec.to_amount >= self.later_tree.allin_threshold_pct / 100 * self._effective_stack(obs):
                return None  # the tree makes this an all-in
            sizes = [
                self._solve.street_commit(path + (("action", i),), player)
                for i, a in enumerate(node["actions"])
                if a["kind"] not in ("fold", "check", "call")
            ]
            if any(abs(math.log(s / rec.to_amount)) <= math.log(EXACT_SIZE_RATIO) + 1e-9 for s in sizes):
                return None
            pot = obs.pot - sum(p.street_bet for p in obs.players)
            return player, round(100 * rec.to_amount / pot, 2)
        return None

    def _solve_real_bet(self, obs: Observation) -> bool:
        """Solve the street again with the opponent's real bet size when the tree lacks it.
        False: no usable solve is left (the hand goes to the fallback)."""
        if self._real_bet is not None or obs.street not in _PREV:
            return True
        bet = self._off_tree_bet(obs)
        if bet is None:
            return True
        for real_bet in (bet, None):  # None: back to the plain tree when the new one fails
            self._real_bet = real_bet
            try:
                if self._start_street(obs):
                    if real_bet is not None:
                        self.stats["exact_size"] += 1
                        self.stats[f"exact_size_{obs.street.value}"] += 1
                    return True
            except GTOpenError:
                self.stats["exact_size_errors"] += 1
        return False

    def _effective_stack(self, obs: Observation) -> int:
        """Chips each player can still put in from the start of this street."""
        return min(p.stack + p.street_bet for p in obs.players)

    def _flop_ranges(self, obs: Observation, pf_path: tuple[int, ...], node) -> tuple[str, str]:
        """(range_oop, range_ip) a live flop solve starts from: the preflop solution's."""
        return node.export["range_oop"], node.export["range_ip"]

    def _replay(self, obs: Observation, street: Street, solve: StreetSolve | LibraryStreet) -> Path | None:
        path: Path = ()
        for rec in obs.actions:
            if rec.street is not street:
                continue
            node = solve.node(path)
            if (
                self.beyond_tree
                and node["node_type"] != "action"
                and path
                and rec.kind in (ActionKind.CALL, ActionKind.FOLD)
            ):
                # our answer to a raise beyond the tree (see _beyond_tree): the tree's
                # street already ended at the opponent's translated raise
                continue
            if node["node_type"] != "action" or node["player"] != self._player(obs, rec.seat):
                return None
            i = solve.translate(path, _kind(rec), rec.to_amount, rec.all_in)
            if i is None:
                return None
            path += (("action", i),)
        return path

    @staticmethod
    def _player(obs: Observation, seat: int) -> int:
        """Postflop: 0 = out of position (big blind), 1 = button."""
        return 1 if seat == obs.button else 0

    # -------------------------------------------------------------- helpers
    def _choose(self, probs: list[float], labels: list[tuple[str, int | None]]) -> int:
        """Draw from the mix, or take the top action when it has ``pure_above`` or more."""
        total = sum(probs) or 1.0
        shares = [p / total for p in probs]
        top = max(range(len(shares)), key=lambda i: shares[i])
        self.last_mix = [(k, amt, sh) for (k, amt), sh in zip(labels, shares, strict=True)]
        self.last_pure = self.pure_above is not None and shares[top] >= self.pure_above
        if self.last_pure:
            self.stats["pure_picks"] += 1
            return top
        return self._sample(probs)

    def _sample(self, probs: list[float]) -> int:
        x, acc = self.rng.random() * sum(probs), 0.0
        for i, p in enumerate(probs):
            acc += p
            if x < acc:
                return i
        return max(range(len(probs)), key=lambda i: probs[i])

    @staticmethod
    def _passive(obs: Observation) -> Action:
        return Action.call() if obs.legal.call_amount > 0 else Action.check()

    @staticmethod
    def _aggressive(obs: Observation, to: int, all_in: bool) -> Action:
        legal = obs.legal
        if legal.min_raise_to is None:
            return HeadsUpGtoAgent._passive(obs)
        to = legal.max_raise_to if all_in else max(legal.min_raise_to, min(to, legal.max_raise_to))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)

    def _beyond_tree(self, obs: Observation, path: Path) -> Action | None:
        """Facing a raise the tree has no room for. The opponent's range is his range at
        his last tree decision, weighted by how often he continued (called) there; call
        when the equity against it beats the pot odds, jam when it is far ahead. The next
        street is solved as usual from the tree path (the raise read as a call)."""
        assert self._solve is not None
        combos = self._solve.actor_range(path)
        if not combos:
            return None
        eq = range_equity(obs.hole_cards, obs.board, combos, samples=300, rng=self.rng)
        if eq is None:
            return None
        self.stats["beyond_tree"] += 1
        self.stats[f"beyond_tree_{obs.street.value}"] += 1
        legal = obs.legal
        if eq > 0.7 and legal.min_raise_to is not None:
            return self._aggressive(obs, legal.max_raise_to, all_in=True)
        if eq > legal.call_amount / (obs.pot + legal.call_amount):
            return Action.call()
        return Action.fold()

    def _fallback(self, obs: Observation) -> Action:
        eq = equity(obs.hole_cards, obs.board, 1, samples=200, rng=self.rng)
        legal = obs.legal
        if legal.call_amount > 0:
            if eq > 0.8 and legal.min_raise_to is not None:
                return self._aggressive(obs, legal.min_raise_to + obs.pot, all_in=False)
            return Action.call() if eq > legal.call_amount / (obs.pot + legal.call_amount) else Action.fold()
        if eq > 0.65 and legal.min_raise_to is not None:
            return self._aggressive(obs, max(legal.min_raise_to, obs.pot // 2), all_in=False)
        return Action.check()


def _kind(rec: ActionRecord) -> str:
    return rec.kind.value

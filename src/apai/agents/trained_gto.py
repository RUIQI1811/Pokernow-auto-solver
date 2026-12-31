"""Heads-up GTO agent that answers a trained read of its opponent (:mod:`apai.modeling.trained_read`).

It replaces the counted read of :mod:`apai.agents.offset_gto`. At the start of every street the read says two things,
hand by hand: which hands the opponent still holds, and what he does with each of them at every decision of this
street, at the size he faces there. Both go into the solver: his range at the root, and a lock per hand at every
one of his decisions. Then only our side is solved.

``trust`` is the safety margin. His range is a blend of the read's and the solver's, and at trust p he plays the
read with probability p and the best answer to us otherwise (GTOpen's restricted Nash response).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.agents.offset_gto import ramped_trust
from apai.core.types import ActionKind, HandHistory, Observation, Street
from apai.eval.card_tables import CARD_INDEX, CARDS, COMBOS, HAS_CARD, combo
from apai.modeling.line_state import ALL_IN, FIRST_SIZE, FOLD, PASSIVE, SIZE_EDGES, STREETS, LineState
from apai.modeling.preflop_stats import told
from apai.modeling.trained_read import Belief, Seen, TrainedRead, seen_hand
from apai.solvers.gtopen import GTOpenError
from apai.solvers.locking import _steps
from apai.solvers.postflop import StreetSolve
from apai.solvers.ranges import class_index, class_label

NAMES = [CARDS[a] + CARDS[b] for a, b in COMBOS]
_CLASSES = [class_label(class_index(CARDS[a], CARDS[b])) for a, b in COMBOS]
# a typical size per class, to match a class with the sizes of a tree
_SIZES = np.log([0.3, 0.5, 0.75, 1.0, 1.7, 3.0])
_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)


MAX_DOUBT = 3.0  # the log odds for GTO go no higher than this, so that a player who changes is noticed soon
MIN_TRUST = 0.05  # less trust than this is plain GTO


class PlayerRead:
    """The trained read of one opponent, updated from the public histories of the hands so far. It starts as the
    average person, or as GTO with a model that starts there, and takes in the new hands every 25 hands up to 200, then
    every 50; a model that starts at GTO already every 5 hands up to 25. Used like
    :class:`~apai.agents.offset_gto.ReadTracker`.

    ``half_life``: a hand counts half as much after this many more hands, so the read follows a player who changes his
    style. None: all hands count the same."""

    def __init__(self, opponent: str, model: TrainedRead, half_life: int | None = None) -> None:
        self.opponent, self.model, self.half_life = opponent, model, half_life
        self.hands = self.version = 0  # version: updates so far
        self.read_hands = 0  # hands that are in the read
        self.belief = model.start
        self.odds = np.zeros(
            2
        )  # log odds that he is not playing GTO: from whole hands, from his play after the flop
        self._new: list[Seen] = []

    @property
    def z(self) -> np.ndarray:
        return self.belief.z

    @property
    def proof(self) -> tuple[float, float]:
        """How far his own hands show that he does not play GTO, 0 (not at all) to 1: for his range, and for his play
        after the flop. Always 1 with a model that starts at the average person."""
        if not self.model.starts_at_gto:
            return 1.0, 1.0
        return tuple(np.tanh(np.maximum(self.odds, 0) / 2).tolist())

    def tell(self, vpip: float, pfr: float, hands: int) -> bool:
        """Start from his heads-up VPIP and PFR (shares, over ``hands`` hands). Only before any hand of his is in the read:
        after that his own hands know better. Returns whether the numbers were used."""
        if not self.model.starts_at_gto or self.version:
            return False
        self.belief, odds = told(self.model, vpip, pfr, hands)
        self.odds = np.array([odds, 0.0])
        return True

    def due(self) -> bool:
        """Whether the read takes in the waiting hands now."""
        first = 5 if self.model.starts_at_gto and self.hands <= 25 else 25
        return self.hands % (first if self.hands <= 200 else 50) == 0

    def take_in(self, hands: list[Seen]) -> None:
        self.belief, self.odds = self._with(hands)

    def _with(self, hands: list[Seen]) -> tuple[Belief, np.ndarray]:
        """The belief and the odds once these hands are in them."""
        if not hands:
            return self.belief, self.odds
        belief, odds = self.belief, self.odds
        if self.model.starts_at_gto:  # judged by the read as it was before these hands
            odds = odds + self.model.evidence(hands, belief.z)
        if self.half_life:
            keep = 0.5 ** (len(hands) / self.half_life)
            belief, odds = belief.fade(self.model.start, keep), odds * keep
        return self.model.fit(hands, belief), np.maximum(odds, -MAX_DOUBT)

    def observe(self, hist: HandHistory) -> None:
        hist = hist.public_view()
        if hist.n_players == 2 and self.opponent in hist.players:
            seen = seen_hand(hist, hist.players.index(self.opponent), np.random.default_rng(self.hands))
            if seen is not None:
                self._new.append(seen)
        self.hands += 1
        if self.due():
            self.take_in(self._new)
            self._new = []
            self.version += 1
            self.read_hands = self.hands

    def summary(self) -> list[float]:
        return self.z.round(3).tolist()

    def state(self) -> dict:
        """Everything needed to continue from here. Hands still waiting for the next update are taken in now."""
        b, odds = self._with(self._new)
        return {
            "hands": self.hands,
            "version": self.version,
            "read_hands": self.hands,
            "z": b.z.tolist(),
            "precision": b.precision.tolist(),
            "odds": odds.tolist(),
            "model": self.model.name,
        }

    def restore(self, state: dict) -> None:
        self.hands, self.version = state["hands"], state["version"]
        self.read_hands = state.get("read_hands", self.hands)
        if state["model"] == self.model.name:  # another model's vector means nothing here
            self.belief = Belief(np.array(state["z"]), np.array(state["precision"]))
            self.odds = np.array(state.get("odds", (0.0, 0.0)))
        else:
            self.read_hands = 0


def line_of(obs: Observation) -> tuple[LineState, list[tuple[LineState, int]]]:
    """The state in front of the player to act, and the (state, action class) of every action so far."""
    paid = [0] * len(obs.players)
    for a in obs.actions:
        paid[a.seat] += a.amount
    stack = min(p.stack + x for p, x in zip(obs.players, paid, strict=True))
    state = LineState(obs.button, obs.small_blind, obs.big_blind, stack)
    line = []
    for a in obs.actions:
        if a.kind in _POSTS:
            continue
        while state.street < STREETS.index(a.street):
            state = state.deal(obs.board[: state.street + 3])
        total = state.start[a.seat] + a.to_amount
        line.append((state, state.action_class(a.kind, total)))
        state = state.play(a.kind, total)
    while state.street < STREETS.index(obs.street):
        state = state.deal(obs.board[: state.street + 3])
    return state, line


def starting_depth(obs: Observation) -> float:
    """The smaller of the two stacks at the start of the hand, in big blinds."""
    paid = [sum(a.amount for a in obs.actions if a.seat == i) for i in range(len(obs.players))]
    return min(p.stack + x for p, x in zip(obs.players, paid, strict=True)) / obs.big_blind


def on_tree(chances: np.ndarray, kinds: list[str], sizes: list[float | None], jam: int | None) -> np.ndarray:
    """(1326, actions) the read's chances on the actions of a tree node. ``sizes``: share of the pot of each bet or
    raise; ``jam``: index of the all-in. Bets the tree lacks go to its nearest size, or to calling if it has none."""
    out = np.zeros((len(chances), len(kinds)))
    passive = next(i for i, k in enumerate(kinds) if k in ("check", "call"))
    bets = [i for i, s in enumerate(sizes) if s is not None]
    out[:, passive] = chances[:, PASSIVE]
    if "fold" in kinds:
        out[:, kinds.index("fold")] = chances[:, FOLD]
    small = [i for i in bets if i != jam] or bets
    for c in range(FIRST_SIZE, ALL_IN + 1):
        if not bets:
            at = passive
        elif c == ALL_IN:
            at = jam if jam is not None else max(bets, key=lambda i: sizes[i])
        else:
            at = min(small, key=lambda i: abs(np.log(max(sizes[i], 1e-3)) - _SIZES[c - FIRST_SIZE]))
        out[:, at] += chances[:, c]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


assert len(_SIZES) == len(SIZE_EDGES) + 1


def range_weights(text: str) -> np.ndarray:
    """(1326,) weights of a GTOpen range: hands (``AhKd:0.5``) or classes (``AKs:0.5``)."""
    given = {}
    for part in text.split(","):
        name, _, w = part.partition(":")
        given[name] = float(w or 1)
    return np.array(
        [
            given.get(n, given.get(n[2:] + n[:2], given.get(c, 0.0)))
            for n, c in zip(NAMES, _CLASSES, strict=True)
        ]
    )


def blend(solver: str, read: np.ndarray, trust: float, board: Sequence[str]) -> np.ndarray:
    """(1326,) his range: the read's with weight ``trust``, the solver's with the rest, each summing to 1."""
    free = ~HAS_CARD[[CARD_INDEX[c] for c in board]].any(axis=0)
    gto, read = range_weights(solver) * free, read * free
    read = read / read.sum()
    return trust * read + (1 - trust) * gto / gto.sum()


class TrainedGtoAgent(HeadsUpGtoAgent):
    """``trust``: how far the read is believed, 0 (plain GTO) to 1.
    With a read that starts at GTO, ``trust`` is only for a player whose own hands show that he does not play GTO
    (:attr:`PlayerRead.proof`); until then, and against a player who does, we play plain GTO.
    ``trust_ramp``: a player we have not seen yet gets plain GTO, and the trust climbs evenly to ``trust`` until this
    many of his hands are in the read. None: ``trust`` from the first hand, on the average person."""

    def __init__(
        self,
        client,
        read: PlayerRead,
        trust: float = 0.75,
        trust_ramp: int | None = None,
        name="trained",
        **kwargs,
    ):
        super().__init__(client, name=name, **kwargs)
        self.read, self.full_trust, self.trust_ramp = read, trust, trust_ramp

    @property
    def trust(self) -> float:
        """In what he does after the flop."""
        return self._trust(self.read.proof[1])

    @property
    def range_trust(self) -> float:
        """In the hands he holds."""
        return self._trust(self.read.proof[0])

    def _trust(self, proof: float) -> float:
        trust = proof * ramped_trust(self.full_trust, self.read.read_hands, self.trust_ramp)
        return trust if trust >= MIN_TRUST else 0.0

    def _start_street(self, obs: Observation) -> bool:
        if max(self.trust, self.range_trust) <= 0 or obs.street is Street.PREFLOP:
            return super()._start_street(obs)
        try:
            return self._read_street(obs)
        except GTOpenError:
            self.stats["read_errors"] += 1
            return super()._start_street(obs)

    def _read_street(self, obs: Observation) -> bool:
        t = time.monotonic()
        ranges = self._street_ranges(obs)
        if ranges is None:
            return False
        if obs.street is not Street.FLOP:
            self._later_ranges = ranges  # the previous tree is gone once this one is built
        me, him = self._player(obs, obs.seat), 1 - obs.seat
        state, line = line_of(obs)
        while line and line[-1][0].street == state.street:  # back to where this street began
            state, _ = line.pop()
        mixed = blend(
            ranges[1 - me], self.read.model.reach(line, him, self.read.z), self.range_trust, obs.board
        )
        shape = self.flop_tree if obs.street is Street.FLOP else self.later_tree
        solve = StreetSolve.build(
            self.client,
            list(obs.board),
            *((ranges[0], range_text(mixed)) if me == 0 else (range_text(mixed), ranges[1])),
            obs.pot - sum(p.street_bet for p in obs.players),
            self._effective_stack(obs),
            shape,
        )
        if self.trust > 0:
            self.stats["read_locked_nodes"] += self._lock(solve, state, him, 1 - me)
            self.client._call("POST", "/api/trust", {"trust": None if self.trust >= 1 else self.trust})
        solve.run(self.iterations[obs.street], self.target_exploit_pct)
        self._solve, self._solve_street = solve, obs.street
        self.stats[f"read_{obs.street.value}"] += 1
        self.stats[f"solves_{obs.street.value}"] += 1
        self.stats[f"solve_seconds_{obs.street.value}"] += time.monotonic() - t
        return True

    def _street_ranges(self, obs: Observation) -> tuple[str, str] | None:
        """(range_oop, range_ip) that the solver's own play brings to this street."""
        if obs.street is not Street.FLOP:
            return self._ranges_from_previous_street(obs, list(obs.board))
        path = None if self._pf is None else self._pf_path(obs)
        node = None if path is None else self._pf.node(path)
        return None if node is None or node.export is None else self._flop_ranges(obs, path, node)

    def _lock(self, solve: StreetSolve, state: LineState, him: int, villain: int) -> int:
        """Lock every decision of his on this street to the read, hand by hand. Returns how many."""
        locked, todo = 0, [((), state)]
        while todo:
            path, at = todo.pop()
            node = solve.node(path)
            if node["node_type"] != "action":
                continue
            kinds = [a["kind"] for a in node["actions"]]
            kids = [path + (("action", i),) for i in range(len(kinds))]
            totals = [state.start[at.actor] + solve.street_commit(k, node["player"]) for k in kids]
            bets = [k not in ("fold", "check", "call") for k in kinds]
            if node["player"] == villain:
                pot = at.pot + at.to_call
                sizes = [(x - max(at.paid)) / pot if b else None for x, b in zip(totals, bets, strict=True)]
                jam = next((i for i, x in enumerate(totals) if bets[i] and x >= 0.95 * at.stack), None)
                freqs = on_tree(self.read.model.chances(at, self.read.z), kinds, sizes, jam)
                hands = [h["combo"] for h in node["players"][villain]["hands"]]
                edits = [
                    {"combo": h, "freqs": np.round(freqs[combo((h[:2], h[2:]))], 6).tolist()} for h in hands
                ]
                self.client._call(
                    "POST",
                    "/api/lock",
                    {
                        "path": _steps(path),
                        "mode": {"kind": "hands", "edits": edits},
                        "label": "profile: apai trained read",  # "profile:" puts the lock under the trust dial
                    },
                )
                locked += 1
            for kid, kind, total, bet in zip(kids, kinds, totals, bets, strict=True):
                if kind != "fold":
                    todo.append((kid, at.play(ActionKind.RAISE if bet else ActionKind(kind), total)))
        solve._cache.clear()
        return locked


def range_text(weights: np.ndarray) -> str:
    """A GTOpen range from (1326,) weights, scaled so that the largest is 1."""
    top = weights.max()
    return ",".join(f"{n}:{w:.4g}" for n, w in zip(NAMES, weights / top, strict=True) if w > 1e-4)

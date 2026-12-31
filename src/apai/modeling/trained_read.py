"""The trained read: what a person does with every hand he could hold, learned from real hands of people.

A small network gives the chance of every action (fold, check or call, a bet by size class, all-in) for a
hand, a situation (:mod:`apai.modeling.line_state`) and a player. The player is a short vector ``z``: zero is the
average person, and the vectors of the people it was trained on spread around zero with a variance of one.

* **Start.** Before he has shown anything the opponent is the average person, not the solver. In a model with a
  ``prior`` (``gto_read.npz``) zero is GTO instead: a new opponent plays like the solver until his own hands say otherwise,
  and :meth:`TrainedRead.evidence` tells how clearly they do.
* **Moving toward him.** :meth:`TrainedRead.fit` finds the ``z`` that best explains his hands so far, held back
  toward zero as strongly as real people differ (:class:`Belief`). Every action on every street counts, at the size it faced.
* **His cards.** Hands he did not show count too: the chance of his actions is averaged over the hands he could
  have held. So folds, calls and showdowns are all used, and showdowns do not count double.
* **His range.** The chance of his actions so far with each hand is his range now (:meth:`TrainedRead.reach`).

Trained by ``scripts/train_read.py`` on public hands (docs/phase13-trained-read.md); numpy only at run time.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from apai.core.types import ActionKind, HandHistory
from apai.eval.card_tables import CARD_INDEX, HAS_CARD, combo
from apai.modeling.line_state import (
    FIRST_SIZE,
    N_ACTIONS,
    N_PUBLIC,
    RUNOUTS,
    LineState,
    board_strength,
    hand_features,
    preflop_features,
    walk,
    with_strength,
)

MODEL_FILE = Path(__file__).with_name("trained_read.npz")
GTO_MODEL_FILE = Path(__file__).with_name("gto_read.npz")  # the same network with GTO at zero
COMBOS_PER_HAND = 48  # sampled hands that stand for all he could have held, when fitting


def _silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    return x * s, s + x * s * (1 - s)


@dataclass
class Seen:
    """One finished hand of the opponent, ready for fitting."""

    public: np.ndarray  # (decisions, N_PUBLIC)
    hands: np.ndarray  # (decisions, combos, N_HAND)
    legal: np.ndarray  # (decisions, N_ACTIONS)
    action: np.ndarray  # (decisions,)
    shown: bool  # combo 0 is what he held


@dataclass(frozen=True)
class Belief:
    """What is known of a player: his vector, and how sure of it we are (inverse of the covariance). Takes in new
    hands without needing the old ones again."""

    z: np.ndarray
    precision: np.ndarray

    @classmethod
    def start(cls, dim: int, prior: np.ndarray | None = None) -> Belief:
        """Nothing known. ``prior``: inverse of how far players are spread around zero (default: one each way)."""
        return cls(np.zeros(dim), np.eye(dim) if prior is None else prior)

    def fade(self, start: Belief, keep: float) -> Belief:
        """The same with all hands so far counting only ``keep`` as much, so that a player can change."""
        at_start = start.precision @ start.z
        precision = start.precision + keep * (self.precision - start.precision)
        z = np.linalg.solve(precision, at_start + keep * (self.precision @ self.z - at_start))
        return Belief(z, precision)


def seen_hand(hist: HandHistory, seat: int, rng: np.random.Generator) -> Seen | None:
    """The decisions of ``seat`` in a finished hand, from public information; None if he made none."""
    mine = [(s, a) for s, a in walk(hist) if s.actor == seat]
    if not mine:
        return None
    at, shown = could_hold(hist, seat, rng, COMBOS_PER_HAND)
    pre, n = preflop_features(), len(at)
    hands = []
    for s, _ in mine:
        now = board_strength(s.board, RUNOUTS)[at] if s.board else None
        hands.append(
            np.hstack([pre[at], np.zeros((n, 4), np.float32)]) if now is None else with_strength(pre[at], now)
        )
    legal = np.stack([s.legal() for s, _ in mine])
    action = np.array([a for _, a in mine])
    legal[np.arange(len(action)), action] = True
    return Seen(np.stack([s.features() for s, _ in mine]), np.stack(hands), legal, action, shown)


def could_hold(hist: HandHistory, seat: int, rng: np.random.Generator, n: int) -> tuple[np.ndarray, bool]:
    """``n`` hands that stand evenly for all that ``seat`` could have held, by preflop strength and by strength
    at the end. If he showed his hand it comes first, and the flag is True. If he lost at showdown without
    showing, only hands that lose to the one shown count: leaving that out would make his calls look too strong."""
    shown, other = hist.shown.get(seat), hist.shown.get(1 - seat)
    dead = [CARD_INDEX[c] for c in (*hist.board, *(other or ()))]
    live = ~HAS_CARD[dead].any(axis=0) if dead else np.ones(1326, dtype=bool)
    pre = preflop_features()[:, 5]
    if hist.board:
        end = board_strength(tuple(hist.board), RUNOUTS)[:, 0]
        folded = any(a.kind is ActionKind.FOLD for a in hist.actions)
        if other and not shown and not folded and len(hist.board) == 5:
            live &= end <= end[combo(other)] + 1e-6
        rows = n // 8
        first = np.flatnonzero(live)
        first = first[np.argsort(pre[first], kind="stable")]
        groups = [g[np.argsort(end[g], kind="stable")] for g in np.array_split(first, 8) if len(g)]
        at = np.concatenate([_spread(g, rows, rng) for g in groups])
        at = at if len(at) == n else rng.choice(first, n)
    else:
        first = np.flatnonzero(live)
        at = _spread(first[np.argsort(pre[first], kind="stable")], n, rng)
    if shown:
        at[0] = combo(shown)
    return at, bool(shown)


def _spread(order: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """One of ``order`` from each of ``n`` equal stretches."""
    return order[((np.arange(n) + rng.random(n)) / n * len(order)).astype(int)]


class TrainedRead:
    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        prior = self.w.get("prior")
        self.starts_at_gto = prior is not None
        self.dim = self.w["a.weight"].shape[1] - N_PUBLIC
        self.start = Belief.start(self.dim, None if prior is None else prior.astype(float))
        self.name = f"{zlib.crc32(b''.join(self.w[k].tobytes() for k in sorted(self.w))):08x}"

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> TrainedRead:
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    @classmethod
    def starting_at(cls, start: str) -> TrainedRead:
        """The read whose start, before any hand of the opponent, is the average person ("people") or GTO ("gto")."""
        return cls.load({"people": MODEL_FILE, "gto": GTO_MODEL_FILE}[start])

    def logits(self, x: np.ndarray, hand_part: np.ndarray) -> tuple[np.ndarray, tuple]:
        """``x``: (n, public + z); ``hand_part``: (n, combos, hidden)."""
        w = self.w
        gate = 1 + x @ w["g.weight"].T + w["g.bias"]
        y, dy = _silu((x @ w["a.weight"].T + w["a.bias"])[:, None] + hand_part * gate[:, None])
        v, dv = _silu(y @ w["c.weight"].T + w["c.bias"])
        return (v + y) @ w["d.weight"].T + w["d.bias"], (dy, dv)

    def chances(self, state: LineState, z: np.ndarray) -> np.ndarray:
        """(1326, N_ACTIONS) chance of every action class of the player to act, for each hand."""
        x = np.concatenate([state.features(), z]).astype(np.float32)[None]
        out, _ = self.logits(x, (hand_features(state.board) @ self.w["b.weight"].T)[None])
        out = np.where(state.legal(), out[0], -np.inf)
        out = np.exp(out - out.max(axis=1, keepdims=True))
        return out / out.sum(axis=1, keepdims=True)

    def reach(self, line: Sequence[tuple[LineState, int]], seat: int, z: np.ndarray) -> np.ndarray:
        """(1326,) how likely each hand is played like ``line`` (from :func:`walk`) by ``seat``."""
        out = np.ones(1326)
        for state, action in line:
            if state.actor == seat:
                out *= self.chances(state, z)[:, action]
        return out

    def fit(self, hands: Sequence[Seen], before: Belief | None = None, steps: int = 40) -> Belief:
        """What these hands add to what was known of the player ``before`` them (default: nothing)."""
        from scipy.optimize import minimize

        if before is None:
            before = self.start
        if not hands:
            return before
        surprise = self._surprise(hands)

        def loss(z: np.ndarray) -> tuple[float, np.ndarray]:
            value, grad = surprise(z)
            away = z - before.z
            return value + 0.5 * away @ before.precision @ away, grad + before.precision @ away

        z = minimize(loss, before.z, jac=True, method="L-BFGS-B", options={"maxiter": steps}).x
        # how sharply these hands speak: the curvature of their surprise around the new z
        step = 0.1 * np.eye(self.dim)
        curve = np.array([(surprise(z + d)[1] - surprise(z - d)[1]) / 0.2 for d in step])
        size, axes = np.linalg.eigh((curve + curve.T) / 2)
        return Belief(z, before.precision + (axes * np.maximum(size, 0)) @ axes.T)

    def evidence(self, hands: Sequence[Seen], z: np.ndarray) -> tuple[float, float]:
        """How much better a player with this ``z`` explains the hands than GTO (zero) does: differences of the log chance
        of his folds, calls and bets, first of whole hands, then of his play after the flop given his play before it.
        The size of a bet does not count: betting an odd size is not yet a reason to answer him differently."""
        a, b = (self.line_chances(hands, v) for v in (z, np.zeros(self.dim)))
        return float((a[0] - b[0]).sum()), float((a[1] - b[1]).sum())

    def line_chances(self, hands: Sequence[Seen], z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per hand, the log chance of what he did (fold, check or call, bet), and of the part after the flop."""
        whole, late = [], []
        for h in hands:
            x = np.hstack([h.public, np.tile(z.astype(np.float32), (len(h.public), 1))])
            out, _ = self.logits(x, h.hands @ self.w["b.weight"].T)
            p = np.exp(np.where(h.legal[:, None], out - out.max(axis=2, keepdims=True), -np.inf))
            p /= p.sum(axis=2, keepdims=True)
            did = np.stack(
                [
                    q[:, a] if a < FIRST_SIZE else q[:, FIRST_SIZE:].sum(1)
                    for q, a in zip(p, h.action, strict=True)
                ]
            )
            did = np.log(np.maximum(did, 1e-12))
            before = did[h.public[:, 0] > 0].sum(axis=0)  # preflop
            total = did.sum(axis=0)
            total, before = (x[0] if h.shown else np.log(np.exp(x).mean()) for x in (total, before))
            whole.append(total)
            late.append(total - before)
        return np.array(whole), np.array(late)

    def _surprise(self, hands: Sequence[Seen]) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
        """z -> minus the log chance of what he did in these hands, and its gradient."""
        public = np.concatenate([h.public for h in hands])
        part = np.concatenate([h.hands for h in hands]) @ self.w["b.weight"].T
        legal = np.concatenate([h.legal for h in hands])
        action = np.concatenate([h.action for h in hands])
        first = np.cumsum([0] + [len(h.action) for h in hands[:-1]])
        which = np.repeat(np.arange(len(hands)), [len(h.action) for h in hands])
        shown = np.array([h.shown for h in hands])
        rows = np.arange(len(action))
        w, dim = self.w, self.dim

        def surprise(z: np.ndarray) -> tuple[float, np.ndarray]:
            x = np.hstack([public, np.tile(z.astype(np.float32), (len(public), 1))])
            out, (dy, dv) = self.logits(x, part)
            out = np.where(legal[:, None], out, -1e9)
            p = np.exp(out - out.max(axis=2, keepdims=True))
            p /= p.sum(axis=2, keepdims=True)
            mine = np.log(np.maximum(p[rows, :, action], 1e-12))
            total = np.add.reduceat(mine, first, axis=0)  # (hands, combos)
            total = np.where(shown[:, None], np.where(np.arange(total.shape[1]) == 0, total, -1e9), total)
            top = total.max(axis=1, keepdims=True)
            share = np.exp(total - top)
            size = share.sum(axis=1, keepdims=True)
            value = (top[:, 0] + np.log(size[:, 0])).sum()
            share = share / size
            back = -p * share[which][:, :, None]
            back[rows, :, action] += share[which]
            v = back @ w["d.weight"]
            y = ((v * dv) @ w["c.weight"] + v) * dy
            grad = y.sum(axis=1) @ w["a.weight"][:, -dim:] + (y * part).sum(axis=1) @ w["g.weight"][:, -dim:]
            return -float(value), -grad.sum(axis=0).astype(float)

        return surprise


assert N_ACTIONS == 9  # the network's output

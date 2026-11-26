"""Action probabilities in context: P(fold / check-call / bet-raise | situation, player).

For each context (see ``apai.features.decisions``) every mixture component c has
an action distribution mu[c, ctx], learned from a training pool with each
training player weighted by its posterior over components. A player's
prediction mixes those by the player's own component posterior (from the
statistic counts) and adds the player's own counts in that context as a
Dirichlet update with prior strength ``alpha``:

    P(a) = sum_c r_c * (alpha * mu[c, ctx, a] + n[ctx, a]) / (alpha + n[ctx])

With one component this is plain shrinkage toward the population; with alpha
-> infinity it ignores the player's own context counts.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from apai.features.decisions import FOLD, Context

_SMOOTH = 0.5  # pseudo-count per legal action when estimating mu


def legal_mask(ctx: Context) -> np.ndarray:
    m = np.ones(3)
    if ctx[3] == 0:  # nothing to call: no fold
        m[FOLD] = 0
    return m


class ActionTables:
    """mu[c][ctx] -> [3] action distribution per component, plus a pooled fallback."""

    def __init__(self, n_components: int):
        self.k = n_components
        self.counts: dict[Context, np.ndarray] = defaultdict(lambda: np.zeros((self.k, 3)))
        self.pooled: dict[Context, np.ndarray] = defaultdict(lambda: np.zeros(3))
        self.coarse: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros((self.k, 3)))

    def add(self, ctx: Context, label: int, resp: np.ndarray) -> None:
        self.counts[ctx][:, label] += resp
        self.pooled[ctx][label] += 1
        self.coarse[_coarse(ctx)][:, label] += resp

    def mu(self, ctx: Context) -> np.ndarray:
        """[K, 3]; contexts never seen fall back to a coarser one (street, facing a bet or not)."""
        mask = legal_mask(ctx)
        c = self.counts.get(ctx)
        if c is None or c.sum() < 5:
            c = self.coarse.get(_coarse(ctx), np.zeros((self.k, 3)))
        p = (c + _SMOOTH) * mask
        return p / p.sum(1, keepdims=True)


def _coarse(ctx: Context) -> tuple:
    return (ctx[0], ctx[3] > 0)


class PlayerActions:
    """A player's own counts per context."""

    def __init__(self):
        self.n: dict[Context, np.ndarray] = defaultdict(lambda: np.zeros(3))

    def add(self, ctx: Context, label: int) -> None:
        self.n[ctx][label] += 1


def predict(tables: ActionTables, resp: np.ndarray, own: PlayerActions | None, ctx: Context, alpha: float):
    mu = tables.mu(ctx)  # [K, 3]
    n = own.n.get(ctx, np.zeros(3)) if own is not None else np.zeros(3)
    n = n * legal_mask(ctx)
    per = (alpha * mu + n[None]) / (alpha + n.sum())
    p = resp @ per
    return p / p.sum()

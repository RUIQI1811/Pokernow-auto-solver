"""One opponent's fold share as a smooth function of the bet size he faces.

``logit P(fold) = level[cell] + slope * x``, where ``x`` is the pot odds of the bet,
``s / (1 + 2 s)`` for a bet of ``s`` pots, centred on a 3/4-pot bet and in steps of 0.1.
Pot odds flatten out for huge bets, so a jam of 10 pots is not extrapolated far beyond an
overbet.

* The slope is shared by all of the opponent's cells, so every bet he faces, at any size and
  on any street, says something about every other size. That is what the per-size buckets
  (docs/phase6-size-reads.md) could not do: a size he rarely faced had no read.
* Each cell (street, role, situation) has its own level, pulled toward his average level.
* With little data the slope stays near ``SLOPE``. The six rule bots have 1.1 to 1.5
  (scripts/measure_fold_curve.py), the solver itself about 0.7 on rivers; the prior sits
  between the two. It is never negative: nobody is modelled as folding less to bigger bets.
"""

from __future__ import annotations

import numpy as np

SLOPE, SLOPE_SD = 1.0, 0.4  # prior on the slope
MEAN, MEAN_SD = -0.5, 1.5  # prior on the opponent's average level (fold share 38% at 3/4 pot)
CELL_SD = 0.7  # how far one cell's level strays from his average
# ``split_raises``: how much lower his level is facing a raise than facing a bet. A player who
# is raised has just bet or raised himself, so his range is stronger. Wide on purpose.
RAISED, RAISED_SD = -1.0, 1.0

# fold counts of one cell: pot odds (rounded) -> [folds, chances]
FacingCounts = dict[float, list[int]]


def pot_odds(size: float) -> float:
    """Pot odds of a bet of ``size`` pots, rounded so counts can be grouped."""
    return round(size / (1 + 2 * size), 2)


def _x(odds):
    return (np.asarray(odds, float) - 0.3) / 0.1


def _is_raise(cell: tuple) -> bool:
    return len(cell) == 3 and cell[2].startswith("facing_raise")


class FoldCurve:
    def __init__(self, levels: dict[tuple, float], mean: float, slope: float, raised: float = 0.0) -> None:
        self.levels, self.mean, self.slope, self.raised = levels, mean, slope, raised

    def fold(self, cell: tuple, size: float) -> float:
        """Fold share in ``cell`` facing a bet of ``size`` pots (an unseen cell: his average)."""
        average = self.mean + self.raised * _is_raise(cell)
        z = self.levels.get(cell, average) + self.slope * float(_x(size / (1 + 2 * size)))
        return float(1 / (1 + np.exp(-z)))

    @classmethod
    def fit(cls, cells: dict[tuple, FacingCounts], split_raises: bool = False) -> FoldCurve:
        """Most likely curve given the counts and the priors above (Newton steps).
        ``split_raises``: cells facing a raise get their own average level."""
        keys = list(cells)
        rows = [(i, o, k, n) for i, c in enumerate(keys) for o, (k, n) in cells[c].items() if n]
        m = len(keys)
        # parameters: one offset from the average per cell, the average, the slope, and (last)
        # the shift of the average facing a raise
        extra = int(split_raises)
        X = np.zeros((len(rows), m + 2 + extra))
        k, n = np.zeros(len(rows)), np.zeros(len(rows))
        for j, (i, odds, folds, chances) in enumerate(rows):
            X[j, i], X[j, m], X[j, m + 1] = 1.0, 1.0, _x(odds)
            if split_raises:
                X[j, m + 2] = _is_raise(keys[i])
            k[j], n[j] = folds, chances
        prior = np.concatenate([np.zeros(m), [MEAN, SLOPE, RAISED][: 2 + extra]])
        weight = np.concatenate(
            [np.full(m, CELL_SD**-2.0), [MEAN_SD**-2.0, SLOPE_SD**-2.0, RAISED_SD**-2.0][: 2 + extra]]
        )
        b = prior.copy()
        for _ in range(50):
            p = 1 / (1 + np.exp(-(X @ b)))
            grad = X.T @ (k - n * p) - weight * (b - prior)
            hess = (X * (n * p * (1 - p))[:, None]).T @ X + np.diag(weight)
            step = np.linalg.solve(hess, grad)
            b += np.clip(step, -1.0, 1.0)
            if np.abs(step).max() < 1e-8:
                break
        raised = float(b[m + 2]) if split_raises else 0.0
        levels = {c: b[i] + b[m] + raised * _is_raise(c) for i, c in enumerate(keys)}
        return cls(levels, b[m], max(b[m + 1], 0.0), raised)

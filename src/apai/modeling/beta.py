"""Beta-binomial shrinkage for player statistics.

A player's statistic (say 3-Bet) is a probability p. Across the player pool p
follows Beta(a, b), the population prior. After k successes in n chances the
player's posterior is Beta(a + k, b + n - k): with few chances it stays near
the population mean, with many it approaches k / n. The prior is fitted by
maximum likelihood of the beta-binomial on a training pool (empirical Bayes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats


@dataclass(frozen=True)
class BetaPrior:
    a: float
    b: float

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def strength(self) -> float:
        """Prior weight in equivalent chances."""
        return self.a + self.b


def fit_beta_binomial(k: np.ndarray, n: np.ndarray) -> BetaPrior:
    """Maximum-likelihood Beta(a, b) for per-player counts (k successes out of n)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(n) < 2:
        raise ValueError("need at least two players with chances")

    def nll(x: np.ndarray) -> float:
        a, b = np.exp(x)
        return -np.sum(special.betaln(k + a, n - k + b) - special.betaln(a, b))

    m = np.clip(k.sum() / n.sum(), 1e-3, 1 - 1e-3)
    res = optimize.minimize(nll, np.log([2 * m, 2 * (1 - m)]), method="Nelder-Mead")
    a, b = np.exp(res.x)
    return BetaPrior(float(a), float(b))


def posterior(prior: BetaPrior, k: float, n: float, level: float = 0.95) -> tuple[float, float, float]:
    """Posterior mean and central credible interval."""
    a, b = prior.a + k, prior.b + n - k
    lo, hi = stats.beta.ppf([(1 - level) / 2, (1 + level) / 2], a, b)
    return a / (a + b), float(lo), float(hi)

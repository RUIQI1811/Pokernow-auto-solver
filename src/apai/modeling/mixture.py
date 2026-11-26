"""Mixture-of-Betas population prior over several statistics at once.

A single Beta prior per statistic pulls every player toward one population
mean. Real pools are multi-modal (nits and maniacs are not noise around an
average player), and statistics move together: a player whose VPIP is
clearly low is very likely to 3-bet rarely too. A latent-class model captures
both: the pool is a mixture of K components, and in component c statistic s
follows Beta(a[c, s], b[c, s]), independently across statistics. A player's
counts give a posterior over components (soft style probabilities), and each
statistic's posterior is the matching mixture of updated Betas, so a precise
statistic (VPIP after 50 hands) sharpens a sparse one (3-Bet after 2 chances).

Fitted by EM on a training pool; components are unlabeled styles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

_LO, _HI = np.log(1e-2), np.log(1e4)

# Default for MixturePrior.capped on real players when the prior was fitted on simulated bots:
# on 120 simulated players it costs about 5% relative error and lifts 95% coverage from 0.90 to
# 0.94-0.95 (proto-hu-120-v2-cap.json); on a real log it cut statistics outside their interval
# from 9 to 2.
PRIOR_MAX_STRENGTH = 20.0


def _betabinom_logpmf(k, n, a, b):
    return (
        special.gammaln(n + 1)
        - special.gammaln(k + 1)
        - special.gammaln(n - k + 1)
        + special.betaln(k + a, n - k + b)
        - special.betaln(a, b)
    )


@dataclass
class MixturePrior:
    weights: np.ndarray  # [K]
    a: np.ndarray  # [K, S]
    b: np.ndarray  # [K, S]

    @property
    def k(self) -> int:
        return len(self.weights)

    def capped(self, max_strength: float) -> MixturePrior:
        """Same component means, with each Beta's strength a + b limited to max_strength.

        A prior fitted on simulated bots is very sure of statistics on which the bots barely
        differ (bet sizing, turn c-bets); a real player outside that range is then held at the
        bots' value however much data says otherwise. Capping the strength keeps what the pool
        says about the mean but lets a player's own counts outweigh it after max_strength chances.
        """
        s = self.a + self.b
        f = np.minimum(1.0, max_strength / s)
        return MixturePrior(self.weights.copy(), self.a * f, self.b * f)

    def log_lik(self, k: np.ndarray, n: np.ndarray) -> np.ndarray:
        """[players, K] log-likelihood of each player's counts under each component."""
        k, n = np.atleast_2d(k)[:, None, :], np.atleast_2d(n)[:, None, :]
        return _betabinom_logpmf(k, n, self.a[None], self.b[None]).sum(-1)

    def responsibilities(self, k: np.ndarray, n: np.ndarray) -> np.ndarray:
        lp = self.log_lik(k, n) + np.log(self.weights)[None]
        lp -= lp.max(1, keepdims=True)
        r = np.exp(lp)
        return r / r.sum(1, keepdims=True)

    def posterior(self, k: np.ndarray, n: np.ndarray, level: float = 0.95, grid: int = 4001):
        """Per statistic: posterior mean and central interval for one player. k, n: [S]."""
        k, n = np.asarray(k, float), np.asarray(n, float)
        r = self.responsibilities(k, n)[0]
        a, b = self.a + k[None], self.b + n[None] - k[None]
        means = (r[:, None] * a / (a + b)).sum(0)
        x = np.linspace(0, 1, grid)
        out = []
        for s in range(len(k)):
            cdf = sum(r[c] * special.betainc(a[c, s], b[c, s], x) for c in range(self.k))
            lo = float(np.interp((1 - level) / 2, cdf, x))
            hi = float(np.interp((1 + level) / 2, cdf, x))
            out.append((float(means[s]), lo, hi))
        return out


def _fit_beta_weighted(k, n, w, init):
    def nll(x):
        a, b = np.exp(x)
        return -np.sum(w * (special.betaln(k + a, n - k + b) - special.betaln(a, b)))

    res = optimize.minimize(nll, init, method="L-BFGS-B", bounds=[(_LO, _HI)] * 2)
    return res.x


def fit_mixture(k: np.ndarray, n: np.ndarray, n_components: int, seed: int = 0, iters: int = 200):
    """EM for a mixture of independent Betas. k, n: [players, S] counts."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    players, stats = k.shape
    rng = np.random.default_rng(seed)
    # init: k-means on smoothed logit frequencies
    p = (k + 0.5) / (n + 1)
    z = np.log(p / (1 - p))
    centers = z[rng.choice(players, n_components, replace=False)]
    for _ in range(50):
        lab = np.argmin(((z[:, None] - centers[None]) ** 2).sum(-1), 1)
        centers = np.array(
            [z[lab == c].mean(0) if np.any(lab == c) else centers[c] for c in range(n_components)]
        )
    r = np.full((players, n_components), 1e-3)
    r[np.arange(players), lab] = 1
    r /= r.sum(1, keepdims=True)
    logab = np.zeros((n_components, stats, 2))
    prev = -np.inf
    for _ in range(iters):
        for c in range(n_components):
            for s in range(stats):
                m = np.clip((r[:, c] * k[:, s]).sum() / max((r[:, c] * n[:, s]).sum(), 1e-9), 1e-3, 1 - 1e-3)
                init = logab[c, s] if np.any(logab[c, s]) else np.log([10 * m, 10 * (1 - m)])
                logab[c, s] = _fit_beta_weighted(k[:, s], n[:, s], r[:, c], init)
        prior = MixturePrior(r.mean(0), np.exp(logab[..., 0]), np.exp(logab[..., 1]))
        lp = prior.log_lik(k, n) + np.log(prior.weights)[None]
        ll = special.logsumexp(lp, 1).sum()
        r = np.exp(lp - special.logsumexp(lp, 1, keepdims=True))
        if ll - prev < 1e-4:
            break
        prev = ll
    prior.weights = np.clip(r.mean(0), 1e-6, None)
    prior.weights /= prior.weights.sum()
    return prior, float(ll)

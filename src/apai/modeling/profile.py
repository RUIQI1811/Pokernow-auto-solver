"""Online opponent profiles: counts per player, style changes, posterior summaries.

``OpponentModel`` keeps, for every player, the statistic counts of all hands
seen so far (optionally with exponential forgetting) plus the last ``window``
hands. Every ``check_every`` hands it asks whether the recent window looks like
a different player from the older hands, with a Bayes factor per statistic
summed over statistics:

    log BF = sum_s [ log m(recent_s) + log m(older_s) - log m(recent_s + older_s) ]

where m is the beta-binomial marginal likelihood under the population prior of
that statistic. A large value means "two different rates" explains the counts
much better than "one rate". When it passes ``threshold`` the older counts are
dropped and the profile restarts from the recent window.

The model only ever sees public hand histories, through ``hand_events``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import special

from apai.core.types import HandHistory
from apai.features import hand_events
from apai.modeling.beta import BetaPrior
from apai.modeling.mixture import MixturePrior


@dataclass
class _Player:
    k: np.ndarray
    n: np.ndarray
    recent: deque = field(default_factory=deque)  # per-hand (k, n) arrays, newest last
    hands: int = 0
    since_change: int = 0
    changes: list[int] = field(default_factory=list)  # hand counts at which a change was detected


@dataclass(frozen=True)
class Profile:
    player: str
    hands: int
    hands_since_change: int
    stats: dict[str, tuple[float, float, float, float]]  # stat -> (mean, low95, high95, chances)
    components: np.ndarray  # posterior over mixture components (soft style)


def _log_marginal(k, n, a, b):
    return special.betaln(k + a, n - k + b) - special.betaln(a, b)


class OpponentModel:
    def __init__(
        self,
        prior: MixturePrior,
        stats: list[str],
        base: list[BetaPrior] | None = None,
        half_life: float | None = None,
        window: int = 100,
        check_every: int = 25,
        threshold: float | None = 8.0,
    ) -> None:
        self.prior = prior
        self.stats = list(stats)
        self.index = {s: j for j, s in enumerate(self.stats)}
        # per-statistic population prior for the change test (default: moment match of the mixture)
        if base is None:
            m = (prior.weights[:, None] * prior.a / (prior.a + prior.b)).sum(0)
            base = [BetaPrior(2 * mi + 1e-3, 2 * (1 - mi) + 1e-3) for mi in m]
        self.base_a = np.array([b.a for b in base])
        self.base_b = np.array([b.b for b in base])
        self.decay = 1.0 if half_life is None else 0.5 ** (1 / half_life)
        self.window, self.check_every, self.threshold = window, check_every, threshold
        self.players: dict[str, _Player] = {}

    # --------------------------------------------------------------- input
    def observe(self, hist: HandHistory) -> list[str]:
        """Add one public hand. Returns the players whose style change was detected."""
        per: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in hist.players:
            per[name] = (np.zeros(len(self.stats)), np.zeros(len(self.stats)))
        for e in hand_events(hist):
            j = self.index.get(e.stat)
            if j is not None:
                per[e.player][0][j] += e.hit
                per[e.player][1][j] += 1
        changed = []
        for name, (k, n) in per.items():
            if self.add_counts(name, k, n):
                changed.append(name)
        return changed

    def add_counts(self, name: str, k: np.ndarray, n: np.ndarray) -> bool:
        p = self.players.get(name)
        if p is None:
            p = self.players[name] = _Player(np.zeros(len(self.stats)), np.zeros(len(self.stats)))
        p.k = p.k * self.decay + k
        p.n = p.n * self.decay + n
        p.recent.append((k, n))
        if len(p.recent) > self.window:
            p.recent.popleft()
        p.hands += 1
        p.since_change += 1
        if (
            self.threshold is not None
            and p.since_change >= 2 * self.window
            and p.hands % self.check_every == 0
            and self.change_score(name) > self.threshold
        ):
            rk = sum(x[0] for x in p.recent)
            rn = sum(x[1] for x in p.recent)
            p.k, p.n = rk.copy(), rn.copy()
            p.since_change = len(p.recent)
            p.changes.append(p.hands)
            return True
        return False

    def change_score(self, name: str) -> float:
        p = self.players[name]
        rk = sum(x[0] for x in p.recent)
        rn = sum(x[1] for x in p.recent)
        ok, on = np.maximum(p.k - rk, 0), np.maximum(p.n - rn, 0)
        a, b = self.base_a, self.base_b
        bf = _log_marginal(rk, rn, a, b) + _log_marginal(ok, on, a, b) - _log_marginal(rk + ok, rn + on, a, b)
        return float(bf.sum())

    # -------------------------------------------------------------- output
    def profile(self, name: str) -> Profile:
        p = self.players.get(name) or _Player(np.zeros(len(self.stats)), np.zeros(len(self.stats)))
        post = self.prior.posterior(p.k, p.n)
        comps = self.prior.responsibilities(p.k, p.n)[0]
        stats = {s: (*post[j], float(p.n[j])) for j, s in enumerate(self.stats)}
        return Profile(name, p.hands, p.since_change, stats, comps)

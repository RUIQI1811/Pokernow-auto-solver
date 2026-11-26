"""Opponent profile in four blocks: preflop, postflop as the preflop aggressor, as a preflop
caller, and in limped pots.

Each cell (street, role, situation) holds a player's fold / passive / aggressive counts. The
estimate is a Dirichlet posterior: the population's action mix for that cell as the prior mean,
with a small fixed strength, so a cell with a handful of chances is pulled toward the pool and a
cell with many is the player's own frequency. The strength is kept small on purpose: the pool
can come from simulated bots, and real players sit outside the bots' range on some cells.

Intervals are the Beta marginals of the Dirichlet posterior.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import stats as st

from apai.features.decisions import FOLD
from apai.features.roles import RoleCounts

BLOCKS = {
    "preflop": "翻前",
    "aggressor": "翻前主动方的翻后",
    "caller": "翻前被动方的翻后",
    "limped": "溜入底池",
    "nonraiser": "翻前没加注的翻后（被动方 + 溜入合并）",
}
POSTFLOP = ("flop", "turn", "river")


@dataclass(frozen=True)
class Cell:
    n: int
    probs: tuple[float, float, float]  # fold, passive, aggressive (posterior means)
    intervals: tuple[tuple[float, float], ...]
    size: float | None  # median size of aggressive actions, share of the pot


def legal(situation: str) -> np.ndarray:
    """Folding is only possible with chips to call."""
    m = np.ones(3)
    if situation in ("no_bet", "donk", "probe", "bb_option"):
        m[FOLD] = 0
    return m


def merge_streets(cells: dict[tuple[str, str, str], RoleCounts]) -> dict[tuple[str, str, str], RoleCounts]:
    """Add (\"postflop\", role, situation) cells summed over flop, turn and river, with
    facing_bet and facing_raise merged into facing_bet."""
    out: dict[tuple[str, str, str], RoleCounts] = defaultdict(RoleCounts)
    for (street, role, sit), c in cells.items():
        out[(street, role, sit)] = c
        if street in POSTFLOP:
            m = out[("postflop", role, "facing_bet" if sit.startswith("facing") else sit)]
            m.counts = [x + y for x, y in zip(m.counts, c.counts, strict=True)]
            m.sizes = m.sizes + c.sizes
    return dict(out)


def estimate(
    counts: RoleCounts,
    situation: str,
    prior_mean: np.ndarray | None = None,
    strength: float = 5.0,
    level: float = 0.95,
) -> Cell:
    mask = legal(situation)
    mean = mask / mask.sum() if prior_mean is None else np.asarray(prior_mean, float) * mask
    mean = mean / mean.sum()
    alpha = strength * mean + np.asarray(counts.counts, float) * mask
    alpha = np.where(mask > 0, np.maximum(alpha, 1e-6), 0)
    total = alpha.sum()
    probs = alpha / total
    q = ((1 - level) / 2, (1 + level) / 2)
    intervals = tuple(
        tuple(float(x) for x in st.beta.ppf(q, a, total - a)) if a > 0 else (0.0, 0.0) for a in alpha
    )
    size = float(np.median(counts.sizes)) if counts.sizes else None
    return Cell(counts.n, tuple(float(p) for p in probs), intervals, size)


def population_means(tables: list[dict[tuple[str, str, str], RoleCounts]]) -> dict[tuple, np.ndarray]:
    """Pooled action mix per cell over many players' role tables."""
    tot: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for t in tables:
        for key, c in merge_streets(t).items():
            tot[key] += c.counts
    return {k: (v + 0.5) / (v + 0.5).sum() for k, v in tot.items()}


def profile(
    cells: dict[tuple[str, str, str], RoleCounts],
    population: dict[tuple, np.ndarray] | None = None,
    strength: float = 5.0,
) -> dict[str, dict[tuple[str, str], Cell]]:
    """Blocks, each {(street, situation): Cell}. Postflop streets are also merged.

    ``nonraiser`` pools every postflop action of a player who did not raise preflop (calling a
    raise, limping, checking the big blind): caller and limped cells summed, with every spot
    with nothing to call as ``no_bet``. More hands, but it mixes play against a preflop raiser
    with play in pots nobody raised.
    """
    out: dict[str, dict[tuple[str, str], Cell]] = {b: {} for b in BLOCKS}
    merged = merge_streets(cells)
    pooled: dict[tuple[str, str], RoleCounts] = defaultdict(RoleCounts)
    for (street, role, sit), c in merged.items():
        prior = population.get((street, role, sit)) if population else None
        out[role][(street, sit)] = estimate(c, sit, prior, strength)
        if role in ("caller", "limped"):
            m = pooled[(street, "no_bet" if sit in ("no_bet", "donk", "probe") else sit)]
            m.counts = [x + y for x, y in zip(m.counts, c.counts, strict=True)]
            m.sizes = m.sizes + c.sizes
    for (street, sit), c in pooled.items():
        out["nonraiser"][(street, sit)] = estimate(c, sit, None, strength)
    return out

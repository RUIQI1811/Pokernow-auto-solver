"""Performance metrics in big blinds.

Confidence intervals are computed over independent blocks. In duplicate
matches one block is one deck played in every seat rotation: the hands in
a block share cards and are strongly correlated, so treating them as
independent would make the interval look far tighter than it is.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Summary:
    hands: int
    net_chips: int
    bb_per_100: float
    ci95_bb_per_100: float  # half-width of the 95% interval
    std_bb_per_100: float  # per-100-hand standard deviation (per-hand std x 10)
    max_drawdown_bb: float

    @property
    def interval(self) -> tuple[float, float]:
        return (self.bb_per_100 - self.ci95_bb_per_100, self.bb_per_100 + self.ci95_bb_per_100)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ci_low"], d["ci_high"] = self.interval
        return d


def max_drawdown(cumulative: np.ndarray) -> float:
    if len(cumulative) == 0:
        return 0.0
    peaks = np.maximum.accumulate(np.concatenate([[0.0], cumulative]))[1:]
    return float(np.max(peaks - cumulative)) if len(cumulative) else 0.0


def summarize(results: list[int] | np.ndarray, big_blind: int, block_size: int = 1) -> Summary:
    x = np.asarray(results, dtype=float)
    n = len(x)
    if n == 0:
        return Summary(0, 0, 0.0, math.inf, 0.0, 0.0)
    if block_size < 1 or n % block_size:
        raise ValueError("results length must be a multiple of block_size")
    blocks = x.reshape(-1, block_size).sum(axis=1)
    mean_hand = x.mean()
    if len(blocks) > 1:
        se_hand = blocks.std(ddof=1) / math.sqrt(len(blocks)) / block_size
    else:
        se_hand = math.inf
    std_hand = x.std(ddof=1) if n > 1 else 0.0
    return Summary(
        hands=n,
        net_chips=int(x.sum()),
        bb_per_100=100 * mean_hand / big_blind,
        ci95_bb_per_100=100 * 1.96 * se_hand / big_blind,
        std_bb_per_100=10 * std_hand / big_blind,
        max_drawdown_bb=max_drawdown(np.cumsum(x)) / big_blind,
    )

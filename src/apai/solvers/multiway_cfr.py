"""Three-player postflop CFR to the river on the CPU (the Rust library in ``tools/multiway_cfr``).

GTOpen's own three-player solver is exact in its card removal and takes most of a minute per turn
on one core. This one ignores that the two *opponents* cannot hold the same card, which makes a
terminal some 50 times cheaper; it makes the turns the multiway value network learns from
(docs/phase10-value-net.md). Build it once with ``scripts/build_multiway_cfr.sh``.
"""

from __future__ import annotations

import ctypes
import itertools
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from apai.solvers.postflop import FLOP_TREE

TOOL = Path(__file__).resolve().parents[3] / "tools" / "multiway_cfr"
KINDS = ("action", "chance", "fold", "showdown")
NAMES = ("fold", "check", "call", "bet", "raise")


@dataclass
class Shape:
    """Sizes in percent of the pot by street (flop, turn, river); a raise is a share of the pot
    after calling. The default is ``FLOP_TREE``, the game the heads-up network knows."""

    bets: list[list[float]] = field(default_factory=lambda: [list(s.bet) for s in FLOP_TREE.sizes])
    raises: list[list[float]] = field(default_factory=lambda: [list(s.raise_) for s in FLOP_TREE.sizes])
    max_raises: int = 1  # after the first bet
    allin_threshold: float = 0.85  # a bet of this share of what is behind is all-in


@dataclass
class RootNode:
    kind: str
    player: int
    live: tuple[bool, ...]
    actions: list[tuple[str, float]]  # (name, the player's total on this street after it)
    children: list[int]


def library_path() -> Path | None:
    if env := os.environ.get("MULTIWAY_CFR_LIB"):
        return Path(env)
    name = {"win32": "multiway_cfr.dll", "darwin": "libmultiway_cfr.dylib"}.get(
        sys.platform, "libmultiway_cfr.so"
    )
    p = TOOL / "target" / "release" / name
    return p if p.exists() else None


@lru_cache
def _lib() -> ctypes.CDLL:
    p = library_path()
    if p is None:
        raise RuntimeError("the multiway CFR library is not built: scripts/build_multiway_cfr.sh")
    lib = ctypes.CDLL(str(p))
    ptr, size, f32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float
    lib.mw_new.argtypes = [size, ptr, ptr, size, ptr, size, ptr, f32, f32, ptr, ptr, size, f32, size, ptr]
    lib.mw_new.restype = ptr
    lib.mw_free.argtypes, lib.mw_free.restype = [ptr], None
    lib.mw_run.argtypes, lib.mw_run.restype = [ptr, ctypes.c_uint32], None
    lib.mw_values.argtypes, lib.mw_values.restype = [ptr, ctypes.c_bool, ptr], None
    lib.mw_equity.argtypes, lib.mw_equity.restype = [ptr, ptr], None
    lib.mw_node.argtypes, lib.mw_node.restype = [ptr, size, ptr], size
    lib.mw_strategy.argtypes, lib.mw_strategy.restype = [ptr, size, ptr], None
    lib.mw_lock.argtypes, lib.mw_lock.restype = [ptr, size, ptr], None
    return lib


class MultiwayCfr:
    """``board``: 3 to 5 cards as numbers (rank * 4 + suit), ``ranges``: [3, 1326] weights in
    postflop order, hands in the order of :data:`apai.solvers.value_net.COMBOS`. Values are in chips:
    folding at once is 0, the pot at the root goes to the winner."""

    def __init__(
        self, board: list[int], ranges: np.ndarray, pot: float, stack: float, shape: Shape | None = None,
        threads: int = 1, keep: np.ndarray | None = None,
        live: tuple[bool, ...] = (True, True, True),
    ) -> None:  # fmt: skip
        """``keep``: [1326] more hands to follow, even if a range has them with weight 0 (their
        best-response values are then known too). ``live``: who has not folded; a folded player's
        range still blocks cards."""
        from apai.solvers.value_net import HAS, HOLE, N, hand_scores

        self._ptr = None
        shape = shape or Shape()
        self.pot, self.n_all = float(pot), N
        alive = HAS[:, board].sum(1) == 0
        used = (np.asarray(ranges) > 0).any(0)
        self.hands = np.flatnonzero((used if keep is None else used | keep) & alive)
        self.weights = np.ascontiguousarray(np.asarray(ranges)[:, self.hands], np.float32)
        rest = [c for c in range(52) if c not in board]
        outs = list(itertools.combinations(rest, 5 - len(board)))
        scores = hand_scores(np.array([[*board, *o] for o in outs]))[:, self.hands]
        scores = np.ascontiguousarray(scores, np.int32)
        cards = np.ascontiguousarray(HOLE[self.hands], np.uint8)
        streets = [x for s in range(3) for x in (shape.bets[s], shape.raises[s])]
        counts = np.array([len(x) for x in streets], np.uintp)
        sizes = np.array([y for x in streets for y in x] or [0], np.float32)
        rest_a, live_a = np.array(rest, np.uint8), np.array(live, np.uint8)
        self._ptr = _lib().mw_new(
            len(self.hands), cards.ctypes.data, self.weights.ctypes.data, len(rest), rest_a.ctypes.data,
            len(outs), scores.ctypes.data, pot, stack, counts.ctypes.data, sizes.ctypes.data,
            shape.max_raises, shape.allin_threshold, threads, live_a.ctypes.data,
        )  # fmt: skip

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            _lib().mw_free(self._ptr)
            self._ptr = None

    def run(self, iterations: int) -> MultiwayCfr:
        _lib().mw_run(self._ptr, iterations)
        return self

    def values(self, best_response: bool = False) -> np.ndarray:
        """[3, 1326] value of every hand in chips, the others at their average strategies; nan
        for hands outside the ranges (a best response is known for every hand followed)."""
        out = np.empty((3, len(self.hands)), np.float32)
        _lib().mw_values(self._ptr, best_response, out.ctypes.data)
        if not best_response:
            out[self.weights <= 0] = np.nan  # a hand that is never there has no strategy
        full = np.full((3, self.n_all), np.nan, np.float32)
        full[:, self.hands] = out
        return full

    def equity(self) -> np.ndarray:
        """Turn root: [3, 2, 1326] equity against the next player alone and against the one after
        him, with no more betting."""
        out = np.empty((3, 2, len(self.hands)), np.float32)
        _lib().mw_equity(self._ptr, out.ctypes.data)
        full = np.zeros((3, 2, self.n_all), np.float32)
        full[:, :, self.hands] = out
        return full

    def mass(self) -> np.ndarray:
        """[3, 1326] how often a hand is dealt (its weight times the opponents' hands left)."""
        from apai.solvers.value_net import COMPAT

        left = self.weights @ COMPAT[np.ix_(self.hands, self.hands)]
        out = np.zeros((3, self.n_all), np.float32)
        for p in range(3):
            out[p, self.hands] = self.weights[p] * left[(p + 1) % 3] * left[(p + 2) % 3]
        return out

    def gaps(self) -> np.ndarray:
        """What each player could still gain with a best response, in percent of the pot."""
        m = self.mass()
        gain = np.nan_to_num(self.values(True) - self.values(False))
        return 100 * (m * gain).sum(1) / m.sum(1) / self.pot

    def node(self, i: int = 0) -> RootNode:
        """A node of the root street."""
        buf = np.zeros(64)
        n = _lib().mw_node(self._ptr, i, buf.ctypes.data)
        acts = buf[6:n].reshape(-1, 3)
        return RootNode(
            KINDS[int(buf[0])],
            int(buf[1]),
            tuple(bool(x) for x in buf[2:5]),
            [(NAMES[int(a)], float(to)) for a, _, to in acts],
            [int(c) for _, c, _ in acts],
        )

    def strategy(self, i: int = 0) -> np.ndarray:
        """[actions, 1326] average strategy at a decision of the root street."""
        out = np.empty((len(self.node(i).actions), len(self.hands)), np.float32)
        _lib().mw_strategy(self._ptr, i, out.ctypes.data)
        full = np.zeros((len(out), self.n_all), np.float32)
        full[:, self.hands] = out
        return full

    def lock(self, i: int, strategy: np.ndarray) -> None:
        """Fix a decision of the root street to ``strategy`` ([actions, 1326])."""
        s = np.ascontiguousarray(strategy[:, self.hands], np.float32)
        _lib().mw_lock(self._ptr, i, s.ctypes.data)

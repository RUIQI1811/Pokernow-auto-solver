"""The opponent's preflop range from a read, instead of the GTO range.

The offset GTO agent locks the opponent's postflop decisions to his observed frequencies
(:mod:`apai.solvers.locking`). Those locks are fitted onto whatever range reaches the flop,
and without this module that range is the GTO preflop range: heads-up GTO plays nearly every
hand from the small blind and defends most of the big blind, while the players we read often
play a small fraction. A "folds 60% to a flop bet" read then lands on a much wider range than
the one it was seen on (the node-locking ordering problem: lock the upstream prerequisite
first, then the nodes below it).

Here the opponent's own preflop decisions on the hand's preflop line are moved to his read
(fold / passive / aggressive share per preflop situation), keeping hand-strength order: the
strongest hands take the aggressive share, the next ones the passive share, the rest fold.
Strength is all-in equity against a random hand (:mod:`apai.agents.hu_equity`), not the Chen
order the rule-based bots pick hands by. Within a group (e.g. several raise sizes) a hand
splits like the GTO solution. Our own preflop play is untouched (still GTO); only the range
the flop solve assumes for the opponent changes.

Situations follow :func:`apai.features.roles.role_actions` heads-up: ``open`` (small blind,
first in), ``bb_option`` (big blind after a limp), ``vs_open`` (one raise), ``vs_3bet`` (two or
more).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from apai.agents.hu_equity import HU_EQUITY
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.solvers.preflop import PreflopNode, PreflopSolution
from apai.solvers.ranges import NUM_CLASSES, class_label

_LABEL = {"fold": FOLD, "check": PASSIVE, "call": PASSIVE, "raise": AGGRESSIVE, "jam": AGGRESSIVE}
# situation -> [fold, passive, aggressive] read, or None for no read
PreflopTargets = Callable[[str], "np.ndarray | None"]

_CLASSES = [class_label(i) for i in range(NUM_CLASSES)]
COMBOS = np.array([6 if len(c) == 2 else 4 if c.endswith("s") else 12 for c in _CLASSES], float)
STRENGTH = np.array([HU_EQUITY[c] for c in _CLASSES])


def situation(sol: PreflopSolution, path: tuple[int, ...]) -> str:
    """Preflop situation of the decision at ``path``, as :func:`apai.features.roles.role_actions`
    names it: ``open`` (nobody in), ``vs_limp`` (limpers in), ``bb_option`` (big blind with
    nothing to call), ``vs_open`` (one raise), ``vs_3bet`` (two or more). Heads-up the first
    decision is the small blind's ``open`` and a decision after a limp the big blind's
    ``bb_option``."""
    raises = limps = 0
    for k in range(len(path)):
        act = sol.node(path[:k]).actions[path[k]]
        if act.kind in ("raise", "jam"):
            raises += 1
        elif act.kind == "call" and raises == 0:
            limps += 1
    if raises:
        return "vs_open" if raises == 1 else "vs_3bet"
    if sol.node(path).actor_pos == "BB" and (limps or len(sol.game.positions) > 2):
        return "bb_option"
    return "vs_limp" if limps else "open"


def gto_strategy(node: PreflopNode) -> np.ndarray:
    """Per-class strategy, actions x classes, each column summing to 1."""
    s = np.array(node.strategy, float).reshape(len(node.actions), NUM_CLASSES)
    tot = s.sum(0)
    return np.where(tot > 0, s / np.where(tot > 0, tot, 1), 1.0 / len(node.actions))


def fit_by_strength(
    gto: np.ndarray, kinds: list[str], mass: np.ndarray, target, strength: np.ndarray = STRENGTH
) -> np.ndarray:
    """A strategy (actions x classes) whose ``mass``-weighted fold / passive / aggressive
    shares are ``target``, filled in strength order: the strongest classes are aggressive, the
    next passive, the weakest fold. A class on a boundary is split. Within a group a class
    splits over the group's actions as ``gto`` does (the node's overall split where ``gto``
    never takes that group with the class)."""
    labels = np.array([_LABEL[k] for k in kinds])
    t = np.asarray(target, float).copy()
    legal = np.array([(labels == g).any() for g in range(3)])
    t = np.where(legal, t, 0.0)
    if t.sum() <= 0:
        raise ValueError(f"no legal mass for target {target} at actions {kinds}")
    t /= t.sum()
    total = float(mass.sum())
    order = np.argsort(-strength, kind="stable")
    # each class's slice of [0, total] in strength order; the group bands are
    # aggressive [0, a), passive [a, a + p), fold [a + p, total]
    lo = np.zeros(NUM_CLASSES)
    hi = np.zeros(NUM_CLASSES)
    lo[order] = np.concatenate([[0.0], np.cumsum(mass[order])[:-1]])
    hi[order] = lo[order] + mass[order]
    edges = [(0.0, t[AGGRESSIVE] * total), (t[AGGRESSIVE] * total, (t[AGGRESSIVE] + t[PASSIVE]) * total)]
    edges.append((edges[1][1], total))
    group_share = np.zeros((3, NUM_CLASSES))
    width = hi - lo
    for g, (a, b) in zip((AGGRESSIVE, PASSIVE, FOLD), edges, strict=True):
        overlap = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
        # a class with no mass takes the group at its position
        point = (lo >= a) & (lo < b) if g != FOLD else (lo >= a)
        group_share[g] = np.where(width > 1e-12, overlap / np.where(width > 1e-12, width, 1), point)
    group_share /= np.maximum(group_share.sum(0), 1e-12)
    out = np.zeros_like(gto)
    for g in range(3):
        idx = np.flatnonzero(labels == g)
        if not len(idx):
            continue
        within = gto[idx]
        node_split = (within * mass).sum(1)
        node_split = (
            node_split / node_split.sum() if node_split.sum() > 1e-12 else np.full(len(idx), 1 / len(idx))
        )
        col = within.sum(0)
        split = np.where(col > 1e-9, within / np.where(col > 1e-9, col, 1), node_split[:, None])
        out[idx] = split * group_share[g]
    return out


def villain_reach(
    sol: PreflopSolution,
    path: tuple[int, ...],
    villain_pos: str,
    targets: PreflopTargets,
    weight: float = 1.0,
) -> np.ndarray | None:
    """The villain's per-class reach (0..1, before card removal) at the end of the preflop
    ``path``, with each of his decisions on it moved to his read. None if no decision of his
    on the path has a read (his range is then the GTO one).

    ``weight`` < 1: each read decision plays ``weight`` x the read strategy + the rest GTO
    (a blend back toward the GTO range)."""
    reach = np.ones(NUM_CLASSES)
    used = False
    for k in range(len(path)):
        node = sol.node(path[:k])
        if node is None or node.kind != "action":
            return None
        if node.actor_pos != villain_pos:
            continue
        gto = gto_strategy(node)
        t = targets(situation(sol, path[:k]))
        if t is None:
            reach = reach * gto[path[k]]
            continue
        strat = fit_by_strength(gto, [a.kind for a in node.actions], reach * COMBOS, t)
        if weight < 1:
            strat = weight * strat + (1 - weight) * gto
        reach = reach * strat[path[k]]
        used = True
    return reach if used else None


def range_string(reach: np.ndarray, floor: float = 1e-3) -> str:
    """GTOpen range string (``AA,AKs:0.5,...``), weights scaled so the largest is 1."""
    top = float(reach.max())
    if top <= 0:
        raise ValueError("empty range")
    parts = []
    for c, w in zip(_CLASSES, reach / top, strict=True):
        if w >= 1 - 1e-6:
            parts.append(c)
        elif w >= floor:
            parts.append(f"{c}:{w:.4g}")
    return ",".join(parts)


def read_ranges(
    sol: PreflopSolution,
    path: tuple[int, ...],
    villain_pos: str,
    targets: PreflopTargets,
    weight: float = 1.0,
) -> tuple[str, str] | None:
    """(range_oop, range_ip) at the flop after ``path``: the GTO export with the villain's
    side replaced by his read range (blended toward GTO by ``weight``, see
    :func:`villain_reach`). None when there is no export or no preflop read."""
    node = sol.node(path)
    if node is None or node.export is None:
        return None
    reach = villain_reach(sol, path, villain_pos, targets, weight)
    if reach is None or reach.max() <= 0:
        return None
    ex = node.export
    oop, ip = ex["range_oop"], ex["range_ip"]
    if ex["oop_pos"] == villain_pos:
        oop = range_string(reach)
    else:
        ip = range_string(reach)
    return oop, ip

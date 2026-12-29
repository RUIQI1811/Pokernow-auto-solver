"""Hand-strength helpers for baseline agents.

Preflop: hands ranked by the Chen formula and turned into a "top x% of all
1326 combos" percentile. Postflop: Monte Carlo equity against random hands
for each opponent still in the pot (phevaluator, ~400k evaluations/s).

These are deliberately simple. They power the rule-based opponents used as
fixed baselines; they are not the strategy under study.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache

from phevaluator import evaluate_cards

RANKS = "23456789TJQKA"
SUITS = "cdhs"
FULL_DECK = [r + s for r in RANKS for s in SUITS]


def hand_class(c1: str, c2: str) -> str:
    """'Ah','Kh' -> 'AKs'; 'Td','Tc' -> 'TT'; '9c','Ad' -> 'A9o'."""
    r1, r2 = c1[0], c2[0]
    if RANKS.index(r1) < RANKS.index(r2):
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if c1[1] == c2[1] else "o")


def chen_score(cls: str) -> float:
    points = {"A": 10, "K": 8, "Q": 7, "J": 6, "T": 5}
    hi, lo = cls[0], cls[1]
    hv = points.get(hi, int(hi) / 2 if hi.isdigit() else 0)
    if hi == lo:
        return max(5.0, hv * 2)
    score = hv
    if cls.endswith("s"):
        score += 2
    gap = RANKS.index(hi) - RANKS.index(lo) - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and RANKS.index(hi) < RANKS.index("Q"):
        score += 1
    return math.ceil(score)


def _all_classes() -> list[str]:
    out = []
    for i, hi in enumerate(reversed(RANKS)):
        for lo in reversed(RANKS[: len(RANKS) - i]):
            if hi == lo:
                out.append(hi + lo)
            else:
                out += [hi + lo + "s", hi + lo + "o"]
    return out


def _combos(cls: str) -> int:
    return 6 if len(cls) == 2 else (4 if cls.endswith("s") else 12)


@lru_cache(maxsize=1)
def preflop_percentiles() -> dict[str, float]:
    """Class -> fraction of all combos that are at least as strong (0.0045 = AA ... 1.0)."""
    classes = _all_classes()
    # Chen ties broken by the high card, then the second card, then suitedness.
    classes.sort(
        key=lambda c: (chen_score(c), RANKS.index(c[0]), RANKS.index(c[1]), c.endswith("s")),
        reverse=True,
    )
    total, seen, out = 1326, 0, {}
    for c in classes:
        seen += _combos(c)
        out[c] = seen / total
    return out


def preflop_percentile(c1: str, c2: str) -> float:
    return preflop_percentiles()[hand_class(c1, c2)]


def equity(
    hole: tuple[str, ...],
    board: tuple[str, ...],
    n_opponents: int,
    samples: int = 200,
    rng: random.Random | None = None,
) -> float:
    """Monte Carlo equity (ties count half) against random hands."""
    rng = rng or random.Random()
    n_opponents = max(1, n_opponents)
    dead = set(hole) | set(board)
    stub = [c for c in FULL_DECK if c not in dead]
    need = 5 - len(board) + 2 * n_opponents
    won = 0.0
    for _ in range(samples):
        draw = rng.sample(stub, need)
        runout = list(board) + draw[: 5 - len(board)]
        mine = evaluate_cards(*hole, *runout)  # lower is better
        best_opp = min(
            evaluate_cards(draw[5 - len(board) + 2 * k], draw[6 - len(board) + 2 * k], *runout)
            for k in range(n_opponents)
        )
        if mine < best_opp:
            won += 1
        elif mine == best_opp:
            won += 0.5
    return won / samples


def river_strength(hole: tuple[str, ...], board: tuple[str, ...]) -> float:
    """Share of all hands an opponent could hold that lose to ours on a full board; ties count half."""
    if len(board) != 5:
        raise ValueError("needs the full board")
    mine = evaluate_cards(*hole, *board)  # lower is better
    rest = [c for c in FULL_DECK if c not in hole and c not in board]
    theirs = [evaluate_cards(a, b, *board) for i, a in enumerate(rest) for b in rest[i + 1 :]]
    return sum(1.0 if mine < x else 0.5 if mine == x else 0.0 for x in theirs) / len(theirs)


def range_equity(
    hole: tuple[str, ...],
    board: tuple[str, ...],
    combos: list[tuple[str, float]],
    samples: int = 300,
    rng: random.Random | None = None,
) -> float | None:
    """Monte Carlo equity (ties count half) against one opponent holding ``combos``
    ("AhKd", weight). None when no combo is possible with these cards."""
    rng = rng or random.Random()
    dead = set(hole) | set(board)
    live = [(c, w) for c, w in combos if w > 0 and c[:2] not in dead and c[2:] not in dead]
    if not live:
        return None
    names = [c for c, _ in live]
    weights = [w for _, w in live]
    won = 0.0
    for _ in range(samples):
        opp = rng.choices(names, weights)[0]
        o1, o2 = opp[:2], opp[2:]
        stub = [c for c in FULL_DECK if c not in dead and c != o1 and c != o2]
        runout = list(board) + rng.sample(stub, 5 - len(board))
        mine = evaluate_cards(*hole, *runout)  # lower is better
        theirs = evaluate_cards(o1, o2, *runout)
        won += 1.0 if mine < theirs else 0.5 if mine == theirs else 0.0
    return won / samples


def multi_range_equity(
    hole: tuple[str, ...],
    board: tuple[str, ...],
    ranges: list[list[tuple[str, float]]],
    samples: int = 300,
    rng: random.Random | None = None,
) -> float | None:
    """Monte Carlo share of the pot (ties split) against several opponents, each holding
    a combo from his own weighted range ("AhKd", weight). Opponents' combos that collide
    with each other are redrawn. None when some range has no possible combo."""
    rng = rng or random.Random()
    dead = set(hole) | set(board)
    lives = []
    for combos in ranges:
        live = [(c, w) for c, w in combos if w > 0 and c[:2] not in dead and c[2:] not in dead]
        if not live:
            return None
        lives.append(([c for c, _ in live], [w for _, w in live]))
    won, done = 0.0, 0
    for _ in range(samples * 3):
        if done >= samples:
            break
        taken = set(dead)
        hands = []
        for names, weights in lives:
            opp = rng.choices(names, weights)[0]
            o1, o2 = opp[:2], opp[2:]
            if o1 in taken or o2 in taken:
                break
            taken |= {o1, o2}
            hands.append((o1, o2))
        else:
            stub = [c for c in FULL_DECK if c not in taken]
            runout = list(board) + rng.sample(stub, 5 - len(board))
            mine = evaluate_cards(*hole, *runout)
            best = min(evaluate_cards(a, b, *runout) for a, b in hands)
            if mine < best:
                won += 1.0
            elif mine == best:
                tied = sum(1 for a, b in hands if evaluate_cards(a, b, *runout) == mine)
                won += 1.0 / (tied + 1)
            done += 1
    return won / done if done else None


def class_combos(class_weights: list[float]) -> list[tuple[str, float]]:
    """Expand 169 class weights (GTOpen order, see solvers.ranges) into weighted combos."""
    from apai.solvers.ranges import class_label

    out = []
    for idx, w in enumerate(class_weights):
        if w <= 0:
            continue
        label = class_label(idx)
        r1, r2 = label[0], label[1]
        if r1 == r2:
            for i, s1 in enumerate(SUITS):
                for s2 in SUITS[i + 1 :]:
                    out.append((r1 + s1 + r2 + s2, w))
        elif label.endswith("s"):
            out += [(r1 + s + r2 + s, w) for s in SUITS]
        else:
            out += [(r1 + s1 + r2 + s2, w) for s1 in SUITS for s2 in SUITS if s1 != s2]
    return out

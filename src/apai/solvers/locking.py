"""Lock a villain's whole postflop tree in GTOpen from an opponent profile.

Every villain decision node of the spot gets a lock, so a re-solve moves only the hero:

* nodes whose (street, role, situation) cell has a target get a ``range`` lock: the
  cell's fold / passive / aggressive shares, with the aggressive share split over the
  bet or raise sizes in the proportions the solved strategy already uses;
* every other villain node is frozen as solved (``freeze``), so the villain plays the
  equilibrium wherever we have no read on him.

Roles follow :mod:`apai.features.roles`: the preflop aggressor (fixed for the hand),
the preflop caller, or a limped pot; situations ``no_bet``, ``donk`` (caller betting
before the aggressor acts on this street), ``probe`` (after the aggressor checked),
``facing_bet``, ``facing_raise``.

GTOpen's own profile compiler (``/api/profile_locks``, pinned commit) was not used: in our
tests it left the villain checking or calling about 99% at his first decisions whatever the
profile, while per-node locks hit their targets (see docs/phase5-offset-gto.md).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE
from apai.features.roles import sized
from apai.solvers.gtopen import GTOpenClient

STREETS = ("flop", "turn", "river")
_LABEL = {"fold": FOLD, "check": PASSIVE, "call": PASSIVE, "bet": AGGRESSIVE, "raise": AGGRESSIVE}

# (street, role, situation) -> [fold, passive, aggressive] target shares, or None for no read
Targets = Callable[[str, str, str], "np.ndarray | None"]
# (street, role, situation, size of the bet faced in pots) -> target shares, or None
SizedTargets = Callable[[str, str, str, float], "np.ndarray | None"]
# (street, role, situation) -> (low, high) bounds on those shares (e.g. a confidence box)
Bounds = Callable[[str, str, str], "tuple[np.ndarray, np.ndarray] | None"]


def nearest_in_box(point: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
    """The shares closest to ``point`` (Euclidean) with ``lo <= x <= hi`` and ``sum(x) = 1``,
    or None when no such shares exist. Solved by bisection on the shift ``t`` in
    ``clip(point + t, lo, hi)``, whose sum grows with ``t``."""
    point, lo, hi = (np.asarray(x, float) for x in (point, lo, hi))
    if lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        return None
    a, b = -1.0 - point.max(), 1.0 + 1.0
    for _ in range(100):
        t = (a + b) / 2
        if np.clip(point + t, lo, hi).sum() < 1:
            a = t
        else:
            b = t
    return np.clip(point + (a + b) / 2, lo, hi)


@dataclass
class LockReport:
    locked: int = 0
    gated: int = 0  # nodes with a read whose solved strategy was already inside the bounds
    frozen: int = 0
    # per cell: target and reach-weighted achieved [fold, passive, aggressive] after locking
    cells: dict[tuple[str, str, str], dict] = field(default_factory=dict)


def node_freqs(raw: dict, player: int) -> np.ndarray:
    """Reach-weighted action frequencies of ``player`` at a node."""
    hands = raw["players"][player]["hands"]
    s = np.array([h["strategy"] for h in hands], float)
    w = np.array([h["weight"] * h["reach"] for h in hands], float)
    return (s * w[:, None]).sum(0) / max(w.sum(), 1e-12)


def range_freqs(
    kinds: list[str], current: np.ndarray, target: np.ndarray, raise_to_call: bool = False
) -> list[float]:
    """Per-action frequencies for a range lock: fold / passive / aggressive mass from
    ``target``, the aggressive mass split over sizes like ``current``. Where he cannot raise (facing an all-in),
    ``raise_to_call`` moves the aggressive mass to calling, as hands good enough to raise do;
    otherwise it is spread over folding and calling alike."""
    labels = np.array([_LABEL[k] for k in kinds])
    t = np.asarray(target, float).copy()
    legal = np.array([(labels == g).any() for g in range(3)])
    if raise_to_call and not legal[AGGRESSIVE] and legal[PASSIVE]:
        t[PASSIVE] += t[AGGRESSIVE]
    t = np.where(legal, t, 0.0)
    if t.sum() <= 0:
        raise ValueError(f"no legal mass for target {target} at actions {kinds}")
    t /= t.sum()
    out = np.zeros(len(kinds))
    for g in range(3):
        idx = np.flatnonzero(labels == g)
        if not len(idx):
            continue
        share = current[idx]
        share = share / share.sum() if share.sum() > 1e-9 else np.full(len(idx), 1 / len(idx))
        out[idx] = t[g] * share
    return [float(x) for x in out]


def _steps(path: tuple) -> list[dict]:
    return [{"type": "action", "index": v} if k == "action" else {"type": "card", "card": v} for k, v in path]


def spread(cards: list[str], k: int | None) -> list[str]:
    """``k`` cards spread evenly over ``cards`` (all of them for None). GTOpen lists cards
    in rank order, so taking the first ``k`` would only ever deal low cards."""
    if not k or k >= len(cards):
        return list(cards)
    return [cards[(2 * i + 1) * len(cards) // (2 * k)] for i in range(k)]


@dataclass
class VillainNode:
    path: tuple
    kinds: list[str]
    current: np.ndarray  # solved reach-weighted action frequencies when walked
    cell: tuple[str, str, str]  # (street, role, situation)
    mass: float = 1.0  # how likely the node is reached (both players' reach), when walked
    facing: float | None = None  # size of the bet or raise faced, in pots (needs the pot)


def node_mass(raw: dict) -> float:
    """Chance of reaching a node: the product of both players' reach-weighted range mass
    (ignores card removal between the two ranges)."""
    m = 1.0
    for p in raw["players"][:2]:
        m *= sum(h["weight"] * h["reach"] for h in p["hands"])
    return float(m)


def grouped(kinds: list[str], freqs: np.ndarray) -> np.ndarray:
    """[fold, passive, aggressive] shares from per-action frequencies."""
    g = np.zeros(3)
    for k, f in zip(kinds, freqs, strict=True):
        g[_LABEL[k]] += f
    return g


def relative_targets(
    nodes: list[VillainNode], targets: Targets, clip: float = 5.0
) -> dict[tuple, np.ndarray]:
    """Per node, the read applied as a change from the solved play instead of as fixed shares.

    A read is one set of shares per cell (say, folds 30% facing a bet), but the solved villain
    already folds more to a big bet than to a small one, and so do real players. Locking every
    node of the cell to 30% makes big bets look as safe as small ones. Here each node keeps its
    own solved shares, scaled by ``read / solved average of the cell`` (the average weighted by
    how often each node is reached): a villain who folds less than equilibrium overall folds
    less at every size, still more to big bets than to small ones. The scale per action group
    is clipped to [1/clip, clip]; a group the solve never uses at a node stays unused.
    """
    by_cell: dict[tuple, list[VillainNode]] = {}
    for nd in nodes:
        by_cell.setdefault(nd.cell, []).append(nd)
    out: dict[tuple, np.ndarray] = {}
    for cell, group in by_cell.items():
        read = targets(*cell)
        if read is None:
            continue
        read = np.asarray(read, float)
        w = np.array([max(nd.mass, 0.0) for nd in group])
        if w.sum() <= 0:
            w = np.ones(len(group))
        solved = np.array([grouped(nd.kinds, nd.current) for nd in group])
        avg = (solved * w[:, None]).sum(0) / w.sum()
        scale = np.clip(read / np.maximum(avg, 1e-6), 1 / clip, clip)
        scale = np.where(avg > 1e-6, scale, 1.0)
        for nd, sv in zip(group, solved, strict=True):
            legal = np.array([any(_LABEL[k] == g for k in nd.kinds) for g in range(3)])
            t = np.where(legal, sv * scale, 0.0)
            # a legal group the solve never uses but the read wants (e.g. never raises
            # here in equilibrium, raises sometimes in the read): give it the read's share
            t = np.where(legal & (sv < 1e-6) & (avg <= 1e-6), read, t)
            out[id(nd)] = t / t.sum() if t.sum() > 0 else read
    return out


def villain_nodes(
    client: GTOpenClient,
    villain: int,
    preflop_aggressor: int | None,
    max_cards: int | None = None,
    streets: set[str] | None = None,
    pot: float | None = None,
    tag_sizes: bool = True,
) -> list[VillainNode]:
    """Every decision of ``villain`` (0 OOP, 1 IP) in the solved spot, with its cell.

    The walk reads every node once, which costs a subtree EV pass per node in GTOpen, so
    it is the slow part of locking: walk once per spot and reuse the list for every
    read (style) and trust level, with :func:`apply_locks`.

    ``max_cards``: follow only this many cards (spread over the deck) at each chance node.
    ``streets``: only these streets' decisions (others are left free; the walk stops at a
    chance node when no later street is wanted).
    ``pot``: the spot's starting pot. When given, a node facing a bet gets the size of that
    bet in its situation (``facing_bet@75``, see :func:`apai.features.roles.sized`), to
    match a read kept per size. ``tag_sizes=False``: the cell stays unsized and the exact size
    is only kept in ``VillainNode.facing``, for :func:`apply_locks`' ``sized_targets``.
    """
    role = (
        "limped" if preflop_aggressor is None else "aggressor" if villain == preflop_aggressor else "caller"
    )
    out: list[VillainNode] = []
    root = client._call("POST", "/api/node", {"path": []})
    root_put = root.get("put")

    def faced(raw: dict) -> float | None:
        """Size of the bet the villain faces, as a share of the pot before it (heads-up:
        both players had put in the same before it, so pot before = 2 * villain's total)."""
        if pot is None or root_put is None:
            return None
        tot = [pot / 2 + raw["put"][i] - root_put[i] for i in (0, 1)]
        return (tot[1 - villain] - tot[villain]) / max(2 * tot[villain], 1e-9)

    def visit(path: tuple, street: int, raises: int, aggr_acted: bool) -> None:
        raw = client._call("POST", "/api/node", {"path": _steps(path)})
        kind = raw["node_type"]
        if kind == "terminal":
            return
        if kind == "chance":
            if streets is not None and not any(s in streets for s in STREETS[street + 1 :]):
                return  # nothing left to lock below this card
            for card in spread(raw.get("available_cards") or [], max_cards):
                visit(path + (("card", card),), street + 1, 0, False)
            return
        player = raw["player"]
        kinds = [a["kind"] for a in raw["actions"]]
        st = raw["street"]
        if st != street:  # entering a new street without a chance node (should not happen)
            street, raises, aggr_acted = st, 0, False
        if player == villain:
            if raises:
                situation = "facing_bet" if raises == 1 else "facing_raise"
            elif role == "caller":
                situation = "probe" if aggr_acted else "donk"
            else:
                situation = "no_bet"
            facing = faced(raw) if raises else None
            if tag_sizes:
                situation = sized(situation, facing)
            cell = (STREETS[st], role, situation)
            if streets is None or cell[0] in streets:
                out.append(VillainNode(path, kinds, node_freqs(raw, player), cell, node_mass(raw), facing))
        for i, k in enumerate(kinds):
            r = raises + (1 if _LABEL[k] == AGGRESSIVE else 0)
            acted = aggr_acted or (preflop_aggressor is not None and player == preflop_aggressor)
            visit(path + (("action", i),), street, r, acted)

    visit((), root["street"], 0, False)
    return out


def apply_locks(
    client: GTOpenClient,
    nodes: list[VillainNode],
    targets: Targets,
    mode: str = "fit",
    weight: float = 1.0,
    check: int = 10,
    bounds: Bounds | None = None,
    relative: bool = False,
    sized_targets: SizedTargets | None = None,
    raise_to_call: bool = False,
) -> LockReport:
    """Lock each node of ``nodes`` (from :func:`villain_nodes`) to its cell's read.

    ``mode``: ``fit`` (default) moves the hands that lose the least EV by switching, so a
    villain who folds more folds his weakest hands; ``range`` scales every hand evenly, which
    makes him fold strong hands too and overstates what can be won.
    ``weight``: how far to move from the solved strategy toward the read, per node:
    target = weight * read + (1 - weight) * solved. 1 locks the read itself; GTOpen's trust
    dial (``/api/trust``, restricted Nash response) acts on locks labelled ``profile:``,
    which these are, and is the better safety dial: at trust p the villain plays the read
    with probability p and is otherwise free to answer the hero.
    ``check``: read back the achieved frequencies at up to this many nodes per cell (each
    read-back costs a node walk; 0 skips the check).
    ``bounds``: per-cell bounds on the read (a confidence box). The node's target becomes
    the shares inside the box closest to its solved strategy, so the villain is moved off
    equilibrium only as far as the evidence demands; a node whose solved strategy is already
    inside the box is frozen as solved (``rep.gated``).
    A node whose cell has no read is frozen as solved.
    ``relative``: apply the read as a change from each node's solved shares (see
    :func:`relative_targets`), so the villain still answers big bets differently from small
    ones; ``bounds`` are not used then.
    ``sized_targets``: the read at nodes that face a bet of known size (``VillainNode.facing``),
    used there instead of ``targets``.
    ``raise_to_call``: facing an all-in, his raising share calls (see :func:`range_freqs`).
    """
    rep = LockReport()
    achieved: dict[tuple, list] = {}
    rel = relative_targets(nodes, targets) if relative else None
    if rel is not None:
        bounds = None
    for nd in nodes:
        if sized_targets is not None and nd.facing is not None:
            target = sized_targets(*nd.cell, nd.facing)
        else:
            target = rel.get(id(nd)) if rel is not None else targets(*nd.cell)
        solved = np.zeros(3)
        for k, f in zip(nd.kinds, nd.current, strict=True):
            solved[_LABEL[k]] += f
        box = bounds(*nd.cell) if (bounds is not None and target is not None) else None
        if box is not None:
            near = nearest_in_box(solved, *box)
            if near is not None:
                if np.abs(near - solved).max() < 1e-3:
                    rep.gated += 1
                    target = None
                else:
                    target = near
        if target is not None and weight < 1.0:
            target = weight * np.asarray(target, float) + (1 - weight) * solved
        if target is None:
            client._call("POST", "/api/lock", {"path": _steps(nd.path), "mode": {"kind": "freeze"}})
            rep.frozen += 1
            continue
        client._call(
            "POST",
            "/api/lock",
            {
                "path": _steps(nd.path),
                "mode": {"kind": mode, "freqs": range_freqs(nd.kinds, nd.current, target, raise_to_call)},
                # the "profile:" prefix makes GTOpen's trust dial (restricted Nash
                # response) treat this lock as a read on the villain
                "label": f"profile: apai {'/'.join(nd.cell)}",
            },
        )
        rep.locked += 1
        a = achieved.setdefault(nd.cell, [np.asarray(target, float), [], 0])
        a[2] += 1
        if len(a[1]) < check:
            raw = client._call("POST", "/api/node", {"path": _steps(nd.path)})
            grp = np.zeros(3)
            for k, f in zip(nd.kinds, node_freqs(raw, raw["player"]), strict=True):
                grp[_LABEL[k]] += f
            a[1].append(grp)
    for cell, (target, grps, n) in achieved.items():
        rep.cells[cell] = {
            "target": target.round(3).tolist(),
            "achieved": np.mean(grps, 0).round(3).tolist() if grps else None,
            "nodes": n,
        }
    return rep


def lock_villain(
    client: GTOpenClient,
    villain: int,
    preflop_aggressor: int | None,
    targets: Targets,
    max_cards: int | None = None,
    mode: str = "fit",
    weight: float = 1.0,
    check: int = 10,
    bounds: Bounds | None = None,
) -> LockReport:
    """Walk the solved spot and lock every decision of ``villain`` (0 OOP, 1 IP) to its read:
    :func:`villain_nodes` then :func:`apply_locks`."""
    nodes = villain_nodes(client, villain, preflop_aggressor, max_cards)
    return apply_locks(client, nodes, targets, mode, weight, check)

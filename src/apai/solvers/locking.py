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
from apai.solvers.gtopen import GTOpenClient

STREETS = ("flop", "turn", "river")
_LABEL = {"fold": FOLD, "check": PASSIVE, "call": PASSIVE, "bet": AGGRESSIVE, "raise": AGGRESSIVE}

# (street, role, situation) -> [fold, passive, aggressive] target shares, or None for no read
Targets = Callable[[str, str, str], "np.ndarray | None"]


@dataclass
class LockReport:
    locked: int = 0
    frozen: int = 0
    # per cell: target and reach-weighted achieved [fold, passive, aggressive] after locking
    cells: dict[tuple[str, str, str], dict] = field(default_factory=dict)


def node_freqs(raw: dict, player: int) -> np.ndarray:
    """Reach-weighted action frequencies of ``player`` at a node."""
    hands = raw["players"][player]["hands"]
    s = np.array([h["strategy"] for h in hands], float)
    w = np.array([h["weight"] * h["reach"] for h in hands], float)
    return (s * w[:, None]).sum(0) / max(w.sum(), 1e-12)


def range_freqs(kinds: list[str], current: np.ndarray, target: np.ndarray) -> list[float]:
    """Per-action frequencies for a range lock: fold / passive / aggressive mass from
    ``target``, the aggressive mass split over sizes like ``current``."""
    labels = np.array([_LABEL[k] for k in kinds])
    t = np.asarray(target, float).copy()
    legal = np.array([(labels == g).any() for g in range(3)])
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


def villain_nodes(
    client: GTOpenClient,
    villain: int,
    preflop_aggressor: int | None,
    max_cards: int | None = None,
    streets: set[str] | None = None,
) -> list[VillainNode]:
    """Every decision of ``villain`` (0 OOP, 1 IP) in the solved spot, with its cell.

    The walk reads every node once, which costs a subtree EV pass per node in GTOpen, so
    it is the slow part of locking: walk once per spot and reuse the list for every
    read (style) and trust level, with :func:`apply_locks`.

    ``max_cards``: follow only this many cards (spread over the deck) at each chance node.
    ``streets``: only these streets' decisions (others are left free; the walk stops at a
    chance node when no later street is wanted).
    """
    role = (
        "limped" if preflop_aggressor is None else "aggressor" if villain == preflop_aggressor else "caller"
    )
    out: list[VillainNode] = []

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
            cell = (STREETS[st], role, situation)
            if streets is None or cell[0] in streets:
                out.append(VillainNode(path, kinds, node_freqs(raw, player), cell))
        for i, k in enumerate(kinds):
            r = raises + (1 if _LABEL[k] == AGGRESSIVE else 0)
            acted = aggr_acted or (preflop_aggressor is not None and player == preflop_aggressor)
            visit(path + (("action", i),), street, r, acted)

    root = client._call("POST", "/api/node", {"path": []})
    visit((), root["street"], 0, False)
    return out


def apply_locks(
    client: GTOpenClient,
    nodes: list[VillainNode],
    targets: Targets,
    mode: str = "fit",
    weight: float = 1.0,
    check: int = 10,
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
    A node whose cell has no read is frozen as solved.
    """
    rep = LockReport()
    achieved: dict[tuple, list] = {}
    for nd in nodes:
        target = targets(*nd.cell)
        if target is not None and weight < 1.0:
            solved = np.zeros(3)
            for k, f in zip(nd.kinds, nd.current, strict=True):
                solved[_LABEL[k]] += f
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
                "mode": {"kind": mode, "freqs": range_freqs(nd.kinds, nd.current, target)},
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
) -> LockReport:
    """Walk the solved spot and lock every decision of ``villain`` (0 OOP, 1 IP) to its read:
    :func:`villain_nodes` then :func:`apply_locks`."""
    nodes = villain_nodes(client, villain, preflop_aggressor, max_cards)
    return apply_locks(client, nodes, targets, mode, weight, check)

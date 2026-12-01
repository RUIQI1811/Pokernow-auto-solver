"""Precomputed flop strategies (the "flop library").

Solving a heads-up flop takes about a minute on a CPU, too slow for large
simulations. The library stores, for each preflop line, stack depth and
strategically distinct flop, the solved strategy of every flop-street
decision. At play time the flop is a table lookup; the turn and river are
still solved live from ranges computed out of the stored flop strategies.

Flops that differ only by a relabelling of suits are the same game, so only
1,755 canonical flops are stored. A real flop is mapped to its canonical
form with a suit permutation, and the hole cards are mapped with the same
permutation before the lookup.

File layout: ``<root>/<line>/<stack>bb/<canonical flop>.npz``, one file per
flop, so the library can be built in any order, resumed, and split across
machines.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from apai.solvers.gtopen import GTOpenClient
from apai.solvers.ranges import RANKS, SUITS

DECK = [r + s for r in RANKS for s in SUITS]
COMBOS = [a + b for a, b in itertools.combinations(DECK, 2)]  # 1326, cards in DECK order
COMBO_INDEX = {c: i for i, c in enumerate(COMBOS)}
FORMAT_VERSION = 1


def combo_index(c1: str, c2: str) -> int:
    a, b = (c1, c2) if DECK.index(c1) < DECK.index(c2) else (c2, c1)
    return COMBO_INDEX[a + b]


# ------------------------------------------------------------ suit isomorphism
_PERMS = [dict(zip(SUITS, p, strict=True)) for p in itertools.permutations(SUITS)]


def _apply(perm: dict[str, str], cards: Iterable[str]) -> list[str]:
    return [c[0] + perm[c[1]] for c in cards]


def _flop_key(cards: Iterable[str]) -> tuple[int, ...]:
    return tuple(sorted((DECK.index(c) for c in cards), reverse=True))


def canonical_flop(cards: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Canonical flop string and the suit map (real suit -> canonical suit)."""
    cards = list(cards)
    best_key, best_perm = None, None
    for perm in _PERMS:
        key = _flop_key(_apply(perm, cards))
        if best_key is None or key < best_key:
            best_key, best_perm = key, perm
    assert best_key is not None and best_perm is not None
    return "".join(DECK[i] for i in best_key), best_perm


@cache
def all_canonical_flops() -> list[str]:
    return sorted({canonical_flop(f)[0] for f in itertools.combinations(DECK, 3)})


def split_cards(s: str) -> list[str]:
    return [s[i : i + 2] for i in range(0, len(s), 2)]


# ------------------------------------------------------------------- entries
@dataclass
class FlopEntry:
    """Flop-street strategy for one canonical flop.

    Amounts are fractions of the pot at the start of the flop, so an entry
    can be used when the real pot differs from the one it was solved with.
    """

    flop: str
    weights: np.ndarray  # [2, 1326] starting range weights (0 = OOP, 1 = IP)
    nodes: dict[tuple[int, ...], dict[str, Any]]  # path -> {"type", "player", "actions", "commits"}
    strategies: dict[tuple[int, ...], np.ndarray]  # path -> [1326, n_actions]
    meta: dict[str, Any]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.strategies)
        index = {
            "version": FORMAT_VERSION,
            "flop": self.flop,
            "meta": self.meta,
            "nodes": [[list(p), self.nodes[p]] for p in sorted(self.nodes)],
            "strategy_paths": [list(p) for p in keys],
        }
        arrays = {f"s{i}": self.strategies[p].astype(np.float16) for i, p in enumerate(keys)}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            index=np.frombuffer(json.dumps(index).encode(), dtype=np.uint8),
            weights=self.weights.astype(np.float16),
            **arrays,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> FlopEntry:
        with np.load(path) as z:
            index = json.loads(z["index"].tobytes())
            if index["version"] != FORMAT_VERSION:
                raise ValueError(f"{path}: format {index['version']}, expected {FORMAT_VERSION}")
            nodes = {tuple(p): n for p, n in index["nodes"]}
            strategies = {
                tuple(p): z[f"s{i}"].astype(np.float32) for i, p in enumerate(index["strategy_paths"])
            }
            return cls(index["flop"], z["weights"].astype(np.float32), nodes, strategies, index["meta"])


def build_entry(client: GTOpenClient, flop: str, pot: float, meta: dict[str, Any]) -> FlopEntry:
    """Read the flop-street strategy out of the spot currently solved in ``client``."""
    nodes: dict[tuple[int, ...], dict[str, Any]] = {}
    strategies: dict[tuple[int, ...], np.ndarray] = {}
    weights = np.zeros((2, len(COMBOS)), dtype=np.float32)

    root = client.node([])
    root_put = root["put"]
    for p in (0, 1):
        for h in root["players"][p]["hands"]:
            weights[p, combo_index(h["combo"][:2], h["combo"][2:])] = h["weight"]

    def visit(path: tuple[int, ...], raw: dict[str, Any]) -> None:
        if raw["node_type"] != "action" or raw["street"] != 0:  # 0 = flop
            nodes[path] = {"type": "chance" if raw["node_type"] == "chance" else "terminal"}
            return
        player = raw["player"]
        actions = [a["kind"] for a in raw["actions"]]
        children = [client.node([("action", i) for i in path + (i,)]) for i in range(len(actions))]
        commits = [(c["put"][player] - root_put[player]) / pot for c in children]
        strat = np.zeros((len(COMBOS), len(actions)), dtype=np.float32)
        for h in raw["players"][player]["hands"]:
            strat[combo_index(h["combo"][:2], h["combo"][2:])] = h["strategy"]
        nodes[path] = {"type": "action", "player": player, "actions": actions, "commits": commits}
        strategies[path] = strat
        for i, child in enumerate(children):
            visit(path + (i,), child)

    visit((), root)
    return FlopEntry(flop, weights, nodes, strategies, meta)


# -------------------------------------------------------------------- lookup
class FlopLibrary:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._cache: dict[Path, FlopEntry | None] = {}

    def path(self, line: str, stack_bb: float, canon: str) -> Path:
        return self.root / line / f"{stack_bb:g}bb" / f"{canon}.npz"

    def lookup(self, line: str, stack_bb: float, flop: list[str]) -> LibraryStreet | None:
        canon, perm = canonical_flop(flop)
        p = self.path(line, stack_bb, canon)
        if p not in self._cache:
            self._cache[p] = FlopEntry.load(p) if p.exists() else None
        entry = self._cache[p]
        return None if entry is None else LibraryStreet(entry, perm, flop)


class LibraryStreet:
    """A stored flop, with the same interface the agent uses for a live ``StreetSolve``."""

    def __init__(self, entry: FlopEntry, perm: dict[str, str], real_flop: list[str], pot: float = 1.0):
        self.entry = entry
        self.perm = perm
        self.real_flop = real_flop
        self.pot = pot  # real pot at the start of the flop; set by the agent

    def _key(self, path: tuple[tuple[str, Any], ...]) -> tuple[int, ...] | None:
        out = []
        for kind, v in path:
            if kind != "action":
                return None
            out.append(v)
        return tuple(out)

    def node(self, path: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
        key = self._key(path)
        n = None if key is None else self.entry.nodes.get(key)
        if n is None:
            return {"node_type": "unknown"}
        if n["type"] != "action":
            return {"node_type": n["type"]}
        return {
            "node_type": "action",
            "player": n["player"],
            "actions": [{"kind": k} for k in n["actions"]],
        }

    def street_commit(self, path: tuple[tuple[str, Any], ...], player: int) -> float:
        """Chips ``player`` has put in on the flop after the last action of ``path``."""
        key = self._key(path)
        total = 0.0
        for depth in range(1, len(key) + 1):
            parent = self.entry.nodes[key[: depth - 1]]
            if parent["player"] == player:
                total = parent["commits"][key[depth - 1]] * self.pot
        return total

    def strategy(
        self, path: tuple[tuple[str, Any], ...], player: int, hole: tuple[str, str]
    ) -> list[float] | None:
        key = self._key(path)
        strat = None if key is None else self.entry.strategies.get(key)
        if strat is None:
            return None
        c1, c2 = _apply(self.perm, hole)
        row = strat[combo_index(c1, c2)]
        s = float(row.sum())
        return None if s <= 0 else (row / s).tolist()

    def translate(self, path, kind: str, to_amount: float, all_in: bool) -> int | None:
        key = self._key(path)
        n = None if key is None else self.entry.nodes.get(key)
        if n is None or n["type"] != "action":
            return None
        acts = n["actions"]
        if kind == "fold":
            return next((i for i, a in enumerate(acts) if a == "fold"), None)
        if kind in ("check", "call"):
            return next((i for i, a in enumerate(acts) if a in ("check", "call")), None)
        aggressive = [i for i, a in enumerate(acts) if a not in ("fold", "check", "call")]
        if not aggressive:
            return next((i for i, a in enumerate(acts) if a in ("check", "call")), None)
        commits = {i: n["commits"][i] * self.pot for i in aggressive}
        if all_in:
            return max(aggressive, key=lambda i: commits[i])
        return min(aggressive, key=lambda i: abs(math.log(max(commits[i], 1e-9) / max(to_amount, 1e-9))))

    def actor_range(self, path) -> list[tuple[str, float]] | None:
        """The range of the player who took the last action of ``path``, after it
        (combo in real suits, reach weight)."""
        key = self._key(path)
        if not key or self.entry.nodes.get(key[:-1], {}).get("type") != "action":
            return None
        actor = self.entry.nodes[key[:-1]]["player"]
        reach = self.entry.weights[actor].copy()
        for depth in range(len(key)):
            n = self.entry.nodes[key[:depth]]
            if n["player"] == actor:
                reach = reach * self.entry.strategies[key[:depth]][:, key[depth]]
        inverse = {v: k for k, v in self.perm.items()}
        return [
            ("".join(_apply(inverse, (COMBOS[i][:2], COMBOS[i][2:]))), float(reach[i]))
            for i in np.nonzero(reach > 0)[0]
        ]

    def ranges_after(self, path, board: list[str]) -> tuple[str, str] | None:
        """Both ranges after the flop line in ``path`` (ending with the turn card), in real suits."""
        steps = [v for k, v in path if k == "action"]
        key = tuple(steps)
        if self.entry.nodes.get(key, {}).get("type") != "chance":
            return None
        reach = self.entry.weights.copy()
        for depth in range(len(key)):
            n = self.entry.nodes[key[:depth]]
            reach[n["player"]] *= self.entry.strategies[key[:depth]][:, key[depth]]
        inverse = {v: k for k, v in self.perm.items()}
        dead = set(board)
        out = []
        for p in (0, 1):
            top = float(reach[p].max())
            if top <= 0:
                return None
            parts = []
            for i in np.nonzero(reach[p] / top > 1e-4)[0]:
                c = COMBOS[i]
                real = "".join(_apply(inverse, (c[:2], c[2:])))
                if real[:2] in dead or real[2:] in dead:
                    continue
                parts.append(f"{real}:{reach[p, i] / top:.4g}")
            out.append(",".join(parts))
        return out[0], out[1]

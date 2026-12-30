"""A solved preflop game, copied out of GTOpen into plain Python.

The whole tree is read once after the solve (a heads-up tree has a few dozen
nodes), so lookups never touch the server and several stack depths can be
kept at the same time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from apai.solvers.gtopen import GTOpenClient, PreflopGame
from apai.solvers.ranges import NUM_CLASSES


@dataclass
class PreflopAction:
    label: str
    kind: str  # fold | check | call | raise | jam
    to_bb: float  # actor's total investment after the action


@dataclass
class PreflopNode:
    path: tuple[int, ...]
    kind: str  # "action" or "pot_share"
    actor_pos: str | None
    actions: list[PreflopAction] = field(default_factory=list)
    strategy: list[float] = field(default_factory=list)  # action-major: a * 169 + class
    export: dict[str, Any] | None = None  # postflop ranges at pot_share nodes
    live: list[str] = field(default_factory=list)  # positions still in (LazyPreflop only)
    reaches: dict[str, list[float]] = field(default_factory=dict)  # position -> 169 class fractions

    def probs(self, cls: int) -> list[float]:
        p = [self.strategy[a * NUM_CLASSES + cls] for a in range(len(self.actions))]
        s = sum(p)
        return [x / s for x in p] if s > 0 else [1.0 / len(p)] * len(p)


class PreflopSolution:
    def __init__(self, game: PreflopGame, nodes: dict[tuple[int, ...], PreflopNode], status: dict):
        self.game = game
        self.nodes = nodes
        self.status = status

    @classmethod
    def solve(
        cls, client: GTOpenClient, game: PreflopGame, iterations: int = 3000, target_gap: float = 0.01
    ) -> PreflopSolution:
        client.preflop_build(game)
        status = client.preflop_solve(iterations=iterations, target_gap=target_gap)
        nodes: dict[tuple[int, ...], PreflopNode] = {}

        def crawl(path: tuple[int, ...]) -> None:
            raw = client.preflop_node(list(path))
            node = PreflopNode(path, raw["kind"], raw.get("actor_pos"))
            if raw["kind"] == "action":
                node.actions = [PreflopAction(a["label"], a["kind"], float(a["to"])) for a in raw["actions"]]
                node.strategy = list(raw["strategy"])
                for i, a in enumerate(node.actions):
                    if a.kind != "fold":
                        crawl(path + (i,))
            elif raw["kind"] == "pot_share" and raw.get("exportable"):
                node.export = client.preflop_export(list(path))
            nodes[path] = node

        crawl(())
        return cls(game, nodes, status)

    def node(self, path: tuple[int, ...]) -> PreflopNode | None:
        return self.nodes.get(path)


def translate(node: PreflopNode, kind: str, to_bb: float, all_in: bool) -> int | None:
    """Index of the tree action closest to an observed action.

    ``kind`` is our ActionKind value (fold/check/call/bet/raise). Raises map to
    the nearest raise size on a log scale; an all-in maps to the jam when the
    tree has one.
    """
    acts = node.actions
    if kind == "fold":
        return next((i for i, a in enumerate(acts) if a.kind == "fold"), None)
    if kind in ("check", "call"):
        return next((i for i, a in enumerate(acts) if a.kind in ("check", "call")), None)
    aggressive = [i for i, a in enumerate(acts) if a.kind in ("raise", "jam")]
    if not aggressive:
        return next((i for i, a in enumerate(acts) if a.kind in ("check", "call")), None)
    if all_in:
        jam = [i for i in aggressive if acts[i].kind == "jam"]
        if jam:
            return jam[0]
    return min(aggressive, key=lambda i: abs(math.log(max(acts[i].to_bb, 1e-9) / max(to_bb, 1e-9))))


class LazyPreflop:
    """A preflop game held in GTOpen, read node by node as play reaches it.

    A 6-max tree has far too many nodes to copy out whole the way ``PreflopSolution``
    does for heads-up, so nodes are fetched on first use and cached. The game is solved
    once and kept with GTOpen's own save (``scripts/solve_ring_preflop.py``); a run loads
    the save into its server with ``load``. The server holds one preflop game at a time.

    Besides what ``PreflopSolution`` keeps, a node carries ``reaches`` (per position, the
    fraction of each of the 169 classes still in that player's range; empty when folded)
    and ``live`` (positions still in the hand), which a multiway pot uses as ranges.
    """

    def __init__(self, client: GTOpenClient, game: PreflopGame, name: str | None = None):
        self.client = client
        self.game = game
        self.name = name
        self.nodes: dict[tuple[int, ...], PreflopNode | None] = {}

    @classmethod
    def load(cls, client: GTOpenClient, name: str) -> LazyPreflop:
        info = client.preflop_load(name)
        cfg = info["config"]
        game = PreflopGame(
            positions=list(cfg["positions"]),
            stack_bb=float(cfg["stack"]),
            posts=list(cfg["posts"]),
            open_raises=list(cfg.get("open_raises", [2.5])),
            raise_mults=list(cfg.get("raise_mults", [3.0])),
            limp=bool(cfg.get("limp", False)),
            max_raises=int(cfg.get("max_raises", 4)),
            add_allin=bool(cfg.get("add_allin", True)),
            allin_threshold=float(cfg.get("allin_threshold", 0.4)),
        )
        return cls(client, game, name)

    @classmethod
    def solve(
        cls,
        client: GTOpenClient,
        game: PreflopGame,
        iterations: int = 3000,
        target_gap: float = 0.01,
        save_as: str | None = None,
    ) -> LazyPreflop:
        client.preflop_build(game)
        client.preflop_solve(iterations=iterations, target_gap=target_gap)
        if save_as:
            client.preflop_save(save_as)
        return cls(client, game, save_as)

    def node(self, path: tuple[int, ...]) -> PreflopNode | None:
        if path not in self.nodes:
            self.nodes[path] = self._fetch(path)
        return self.nodes[path]

    def _fetch(self, path: tuple[int, ...]) -> PreflopNode | None:
        try:
            if self.name and getattr(self.client, "preflop_loaded", self.name) != self.name:
                self.client.preflop_load(self.name)  # e.g. a heads-up solve replaced it
            raw = self.client.preflop_node(list(path))
        except Exception:  # noqa: BLE001 - a path the tree does not have
            return None
        node = PreflopNode(path, raw["kind"], raw.get("actor_pos"))
        node.live = [
            p for p, alive in zip(raw.get("positions", []), raw.get("live", []), strict=False) if alive
        ]
        node.reaches = {
            p: list(r)
            for p, r in zip(raw.get("positions", []), raw.get("reaches_all", []), strict=False)
            if r
        }
        if raw["kind"] == "action":
            if raw.get("strategy") is None:  # unreached line: GTOpen gives no strategy
                return None
            node.actions = [PreflopAction(a["label"], a["kind"], float(a["to"])) for a in raw["actions"]]
            node.strategy = list(raw["strategy"])
        elif raw["kind"] == "pot_share" and raw.get("exportable"):
            try:
                node.export = self.client.preflop_export(list(path))
            except Exception:  # noqa: BLE001
                node.export = None
        return node

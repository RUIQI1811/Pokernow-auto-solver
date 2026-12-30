"""One heads-up postflop street solve, with action translation.

The agent re-solves at the start of every street from the real pot and
stacks (see ``agents/gto_hu.py``). Inside a street, observed actions are
mapped onto the solved tree; off-tree bet sizes go to the nearest size, so
any error stays inside one street.

Player 0 is out of position (acts first postflop), player 1 in position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from apai.solvers.gtopen import GTOpenClient, PostflopSpot, StreetSizes
from apai.solvers.ranges import same_combo

Path = tuple[tuple[str, Any], ...]


@dataclass
class TreeShape:
    """Bet/raise sizes (pot percent) for [flop, turn, river] and tree limits."""

    sizes: list[StreetSizes] = field(
        default_factory=lambda: [StreetSizes([33], [100]), StreetSizes([66], [100]), StreetSizes([75], [100])]
    )
    max_raises: int = 2
    add_allin: bool = True
    allin_threshold_pct: float = 85.0


# Sizes that keep a full flop tree (turn and river included) small enough for a CPU:
# one bet and one raise on the flop, one bet on later streets (re-solved with
# TURN_RIVER_TREE once they are reached). About 250k nodes / 0.8 GB for
# heads-up ranges.
FLOP_TREE = TreeShape(
    sizes=[StreetSizes([33], [100]), StreetSizes([66], []), StreetSizes([75], [])],
    max_raises=1,
    add_allin=False,
)
TURN_RIVER_TREE = TreeShape()

# Only sizes PokerNow has a button for (1/2 pot, 3/4 pot, pot, all in), so every suggested
# bet is one click. The flop tree runs to the river, so it keeps one bet size; the turn and
# river trees are solved live and get more. A flop library built with one shape cannot be
# used with the other (build it into its own folder).
PN_FLOP_TREE = TreeShape(
    sizes=[StreetSizes([50], [100]), StreetSizes([75], []), StreetSizes([75], [])],
    max_raises=1,
    add_allin=False,
)
PN_TURN_RIVER_TREE = TreeShape(
    sizes=[StreetSizes([50], [100]), StreetSizes([50, 75], [100]), StreetSizes([50, 75, 100], [100])],
)

# Three bet sizes on every street (1/3, 3/4 and 5/4 pot), raise pot, no all-in action
# (Ruiqi, 2026-12-09): the solve picks the size per board. The flop tree keeps the three
# sizes on the flop only, with one 3/4-pot bet on later streets to stay small; the turn and
# river are re-solved live with all three.
MULTI_SIZES = [33, 75, 125]
MULTI_FLOP_TREE = TreeShape(
    sizes=[StreetSizes(MULTI_SIZES, [100]), StreetSizes([75], []), StreetSizes([75], [])],
    max_raises=1,
    add_allin=False,
)
MULTI_TURN_RIVER_TREE = TreeShape(
    sizes=[StreetSizes(MULTI_SIZES, [100]) for _ in range(3)],
    add_allin=False,
)

# The same with an all-in action on the turn and river (Ruiqi, 2026-12-11): without it the
# multi tree lost ~160 bb/100, mostly from not getting stacks in for value. The flop tree is
# unchanged, so it uses the same flop library (flop_library_multi).
MULTI_ALLIN_TURN_RIVER_TREE = TreeShape(sizes=[StreetSizes(MULTI_SIZES, [100]) for _ in range(3)])

# name -> (flop tree, turn/river tree)
TREES = {
    "default": (FLOP_TREE, TURN_RIVER_TREE),
    "pokernow": (PN_FLOP_TREE, PN_TURN_RIVER_TREE),
    "multi": (MULTI_FLOP_TREE, MULTI_TURN_RIVER_TREE),
    "multi_allin": (MULTI_FLOP_TREE, MULTI_ALLIN_TURN_RIVER_TREE),
}


class StreetSolve:
    def __init__(self, client: GTOpenClient, spot: PostflopSpot, status: dict[str, Any]):
        self.client = client
        self.spot = spot
        self.status = status
        self._cache: dict[Path, dict[str, Any]] = {}
        self.root_put = self.node(())["put"]

    @classmethod
    def solve(
        cls,
        client: GTOpenClient,
        board: list[str],
        range_oop: str,
        range_ip: str,
        pot: float,
        stack: float,
        shape: TreeShape,
        iterations: int,
        target_exploit_pct: float = 0.5,
        bets: dict[int, list[float]] | None = None,
    ) -> StreetSolve:
        """:meth:`build`, then :meth:`run`."""
        out = cls.build(client, board, range_oop, range_ip, pot, stack, shape, bets)
        out.run(iterations, target_exploit_pct)
        return out

    @classmethod
    def build(
        cls,
        client: GTOpenClient,
        board: list[str],
        range_oop: str,
        range_ip: str,
        pot: float,
        stack: float,
        shape: TreeShape,
        bets: dict[int, list[float]] | None = None,
    ) -> StreetSolve:
        """The tree, not solved yet, so that locks can go in first. ``bets``: player -> bet sizes (pot percent)
        that replace ``shape``'s for that player on this street only (raises and later streets keep ``shape``)."""
        street = len(board) - 3
        sizes = [list(shape.sizes), list(shape.sizes)]
        for player, bet in (bets or {}).items():
            sizes[player][street] = replace(shape.sizes[street], bet=list(bet))
        spot = PostflopSpot(
            board="".join(board),
            range_oop=range_oop,
            range_ip=range_ip,
            starting_pot=pot,
            effective_stack=stack,
            oop=sizes[0],
            ip=sizes[1],
            allin_threshold_pct=shape.allin_threshold_pct,
            add_allin=shape.add_allin,
            max_raises=shape.max_raises,
        )
        client.build_spot(spot)
        return cls(client, spot, {})

    def run(self, iterations: int, target_exploit_pct: float = 0.5) -> None:
        self.status = self.client.solve(max_iterations=iterations, target_exploit_pct=target_exploit_pct)
        self._cache.clear()

    # ----------------------------------------------------------------- nodes
    def node(self, path: Path) -> dict[str, Any]:
        if path not in self._cache:
            self._cache[path] = self.client.node(list(path))
        return self._cache[path]

    def street_commit(self, path: Path, player: int) -> float:
        """Chips ``player`` has put in on this street at ``path``."""
        return self.node(path)["put"][player] - self.root_put[player]

    def strategy(self, path: Path, player: int, hole: tuple[str, str]) -> list[float] | None:
        node = self.node(path)
        mine = "".join(hole)
        for h in node["players"][player]["hands"]:
            if same_combo(h["combo"], mine):
                return h.get("strategy")
        return None

    # ----------------------------------------------------------- translation
    def translate(self, path: Path, kind: str, to_amount: float, all_in: bool) -> int | None:
        """Index of the tree action closest to an observed one.

        ``to_amount`` is the actor's total on this street after the action.
        """
        node = self.node(path)
        if node["node_type"] != "action":
            return None
        actor = node["player"]
        acts = node["actions"]
        if kind == "fold":
            return next((i for i, a in enumerate(acts) if a["kind"] == "fold"), None)
        if kind in ("check", "call"):
            return next((i for i, a in enumerate(acts) if a["kind"] in ("check", "call")), None)
        aggressive = [i for i, a in enumerate(acts) if a["kind"] not in ("fold", "check", "call")]
        if not aggressive:  # tree has no raise here: treat it as a call
            return next((i for i, a in enumerate(acts) if a["kind"] in ("check", "call")), None)
        commits = {i: self.street_commit(path + (("action", i),), actor) for i in aggressive}
        if all_in:
            return max(aggressive, key=lambda i: commits[i])
        return min(aggressive, key=lambda i: abs(math.log(max(commits[i], 1e-9) / max(to_amount, 1e-9))))

    # ---------------------------------------------------------------- ranges
    def actor_range(self, path: Path) -> list[tuple[str, float]] | None:
        """The range of the player who took the last action of ``path``, after it
        (combo, reach weight)."""
        if not path or path[-1][0] != "action":
            return None
        node = self.node(path[:-1])
        if node["node_type"] != "action":
            return None
        i = path[-1][1]
        out = []
        for h in node["players"][node["player"]]["hands"]:
            strat = h.get("strategy") or []
            if i < len(strat):
                out.append((h["combo"], h["reach"] * strat[i]))
        return out

    def ranges_after(self, path: Path, board: list[str]) -> tuple[str, str] | None:
        """Both players' ranges at ``path`` (which ends on a dealt card), as range strings."""
        node = self.node(path)
        if node["node_type"] != "action":
            return None
        dead = set(board)
        out = []
        for p in (0, 1):
            live = [
                h
                for h in node["players"][p]["hands"]
                if h["combo"][:2] not in dead and h["combo"][2:] not in dead
            ]
            top = max((h["reach"] for h in live), default=0.0)
            if top <= 0:
                return None
            # Only relative weights matter to the solver; scale so the largest is 1.
            parts = [f"{h['combo']}:{h['reach'] / top:.4g}" for h in live if h["reach"] / top > 1e-4]
            out.append(",".join(parts))
        return out[0], out[1]

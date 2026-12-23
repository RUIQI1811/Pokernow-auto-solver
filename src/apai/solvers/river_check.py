"""Check GTOpen's river solves with code that shares nothing with GTOpen.

Two independent references:

* ``evaluate``: a small dense best-response calculator (numpy + phevaluator). It
  measures how exploitable a strategy pair really is, whichever solver made it.
* ``PokerSolver``: Noam Brown's river solver (MIT,
  https://github.com/noambrown/poker_solver), run as a separate program on exactly
  the same tree and ranges. Its own exploitability figure also checks ``evaluate``.

Two solvers may reach different equilibria, so frequencies are reported, not judged.
What must agree: each solver's claimed exploitability with the one measured here, and
the game value (every strategy pair brackets it, see ``Evaluation.bracket``).

Research tool only: nothing in the agents or the live server uses it.
Build poker_solver with ``scripts/build_poker_solver.sh``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from phevaluator import evaluate_cards

from apai.solvers.postflop import StreetSolve

# poker_solver counts chips in whole numbers; amounts are multiplied by this first.
CHIP_SCALE = 1000


class PokerSolverError(RuntimeError):
    pass


@dataclass
class RiverNode:
    player: int  # who acts; -1 at the end of the hand
    put: tuple[float, float]  # chips in the pot per player, half the starting pot included
    folded: int | None = None  # who folded, at a fold
    actions: list[str] = field(default_factory=list)
    children: list[int] = field(default_factory=list)  # always larger than the node's own index


@dataclass
class RiverTree:
    board: list[str]
    pot: float
    hands: tuple[list[str], list[str]]
    weights: tuple[np.ndarray, np.ndarray]
    nodes: list[RiverNode]


# node index -> (hands of the acting player) x (actions)
Strategy = dict[int, np.ndarray]


@dataclass
class Evaluation:
    """All values in chips, for the average deal, counted from an even split of the pot."""

    value: float  # out-of-position player's result when both follow the strategies
    best_response: tuple[float, float]  # each player's best result against the other's strategy
    pot: float

    @property
    def exploit_pct(self) -> float:
        """Average gain of the two best responses, percent of the pot (GTOpen and
        poker_solver both use this definition)."""
        return 100 * sum(self.best_response) / 2 / self.pot

    @property
    def bracket(self) -> tuple[float, float]:
        """The game's true value for the out-of-position player lies in this interval."""
        return -self.best_response[1], self.best_response[0]


# ----------------------------------------------------------------- from GTOpen
def from_street_solve(solve: StreetSolve) -> tuple[RiverTree, Strategy]:
    """The tree GTOpen built for a river spot, and its strategy on it."""
    spot = solve.spot
    board = [spot.board[i : i + 2] for i in range(0, len(spot.board), 2)]
    if len(board) != 5:
        raise ValueError("river_check needs a five-card board")
    if spot.rake_pct:
        raise ValueError("river_check does not model rake")
    root = solve.node(())
    hands = tuple([h["combo"] for h in root["players"][p]["hands"]] for p in (0, 1))
    weights = tuple(np.array([h["weight"] for h in root["players"][p]["hands"]], float) for p in (0, 1))
    nodes: list[RiverNode] = []
    strategy: Strategy = {}

    def visit(path, parent: RiverNode | None, action: dict | None) -> int:
        node = solve.node(path)
        idx = len(nodes)
        put = (float(node["put"][0]), float(node["put"][1]))
        if node["node_type"] != "action":
            folded = parent.player if action["kind"] == "fold" else None
            nodes.append(RiverNode(-1, put, folded))
            return idx
        player = node["player"]
        me = RiverNode(player, put, None, [a["label"] for a in node["actions"]])
        nodes.append(me)
        by_combo = {h["combo"]: h.get("strategy") for h in node["players"][player]["hands"]}
        n = len(node["actions"])
        # a hand that never gets here has no strategy; what it would do changes nothing
        rows = np.array([by_combo.get(c) or [1 / n] * n for c in hands[player]], float)
        strategy[idx] = rows / rows.sum(axis=1, keepdims=True)
        me.children = [visit((*path, ("action", i)), me, a) for i, a in enumerate(node["actions"])]
        return idx

    visit((), None, None)
    return RiverTree(board, float(spot.starting_pot), hands, weights, nodes), strategy


# ------------------------------------------------------------------ evaluation
class Evaluator:
    """Exact values on one tree. Dense hand-against-hand matrices: slower than a solver's
    sorted sweeps, but short enough to trust."""

    def __init__(self, tree: RiverTree):
        self.tree = tree
        cards = [[(h[:2], h[2:]) for h in hands] for hands in tree.hands]
        ranks = [np.array([evaluate_cards(*h, *tree.board) for h in hs]) for hs in cards]  # low = strong
        blocked = np.array([[bool(set(a) & set(b)) for b in cards[1]] for a in cards[0]])
        self.possible = np.where(blocked, 0.0, 1.0)
        self.beats = np.sign(ranks[1][None, :] - ranks[0][:, None]) * self.possible  # +1: player 0 wins
        self.deals = float(tree.weights[0] @ self.possible @ tree.weights[1])
        if self.deals <= 0:
            raise ValueError("the two ranges have no compatible hands")

    def _against(self, player: int, matrix: np.ndarray, reach: np.ndarray) -> np.ndarray:
        return matrix @ reach if player == 0 else reach @ matrix

    def _end(self, node: RiverNode, player: int, reach: np.ndarray) -> np.ndarray:
        if node.folded is not None:
            sign = -1.0 if node.folded == player else 1.0
            return sign * node.put[node.folded] * self._against(player, self.possible, reach)
        sign = 1.0 if player == 0 else -1.0
        return sign * node.put[0] * self._against(player, self.beats, reach)

    def _values(self, i: int, player: int, reach: np.ndarray, opp: Strategy, own: Strategy | None):
        """Per hand of ``player``, summed over the opponent's reach. ``own`` None = best response."""
        node = self.tree.nodes[i]
        if node.player < 0:
            return self._end(node, player, reach)
        if node.player != player:
            return sum(
                self._values(c, player, reach * opp[i][:, a], opp, own) for a, c in enumerate(node.children)
            )
        vals = np.stack([self._values(c, player, reach, opp, own) for c in node.children], axis=1)
        return vals.max(axis=1) if own is None else (vals * own[i]).sum(axis=1)

    def _total(self, player: int, opp: Strategy, own: Strategy | None) -> float:
        w = self.tree.weights
        return float(w[player] @ self._values(0, player, w[1 - player], opp, own)) / self.deals

    def value(self, oop: Strategy, ip: Strategy) -> float:
        return self._total(0, ip, oop)

    def evaluate(self, strategy: Strategy) -> Evaluation:
        br = (self._total(0, strategy, None), self._total(1, strategy, None))
        return Evaluation(self.value(strategy, strategy), br, self.tree.pot)

    def reach(self, strategy: Strategy, i: int, player: int) -> np.ndarray:
        """``player``'s hand weights on arrival at node ``i``."""

        def walk(j: int, w: np.ndarray) -> np.ndarray | None:
            if j == i:
                return w
            node = self.tree.nodes[j]
            for a, c in enumerate(node.children):
                found = walk(c, w * strategy[j][:, a] if node.player == player else w)
                if found is not None:
                    return found
            return None

        out = walk(0, self.tree.weights[player])
        assert out is not None
        return out

    def frequencies(self, strategy: Strategy, i: int) -> np.ndarray:
        """How often each action is taken at node ``i``, over the acting player's range."""
        w = self.reach(strategy, i, self.tree.nodes[i].player)
        total = w.sum()
        return w @ strategy[i] / total if total > 0 else np.full(strategy[i].shape[1], np.nan)


# ---------------------------------------------------------------- poker_solver
def find_poker_solver() -> Path | None:
    """POKER_SOLVER_BIN, then PATH."""
    if os.environ.get("POKER_SOLVER_BIN"):
        return Path(os.environ["POKER_SOLVER_BIN"])
    found = shutil.which("river_solver_optimized")
    return Path(found) if found else None


@dataclass
class PokerSolverResult:
    strategy: Strategy
    exploit_pct: float  # as poker_solver reports it
    iterations: int
    solve_seconds: float  # its own clock: iterations and exploitability checks
    wall_seconds: float  # with process start, reading the spot and writing the strategy


def to_config(tree: RiverTree) -> dict:
    """``tree`` as a poker_solver subgame file (needs our explicit-tree patch)."""
    half = tree.pot / 2
    chips = [[round((p - half) * CHIP_SCALE) for p in n.put] for n in tree.nodes]
    return {
        "board": tree.board,
        "pot": round(tree.pot * CHIP_SCALE),
        "stack": max(max(c) for c in chips),
        "players": [
            {"hands": h, "weights": [float(x) for x in w]}
            for h, w in zip(tree.hands, tree.weights, strict=True)
        ],
        "tree": [
            {
                "player": n.player,
                "winner": -1 if n.folded is None else 1 - n.folded,
                "contrib": c,
                "next": n.children,
            }
            for n, c in zip(tree.nodes, chips, strict=True)
        ],
    }


def _node_keys(config: dict) -> list[str]:
    """poker_solver names a node by the actions leading to it, e.g. "c/b45000/r90000"."""
    nodes = config["tree"]
    keys = [""] * len(nodes)
    for i, node in enumerate(nodes):
        p = node["player"]
        for c in node["next"]:
            child = nodes[c]
            call = max(node["contrib"]) - node["contrib"][p]
            added = child["contrib"][p] - node["contrib"][p]
            if call == 0:
                tok = "c" if added == 0 else f"b{added}"
            elif added == 0:
                tok = "f"
            else:
                tok = "c" if added == call else f"r{added - call}"
            keys[c] = f"{keys[i]}/{tok}" if keys[i] else tok
    keys[0] = "root"
    return keys


class PokerSolver:
    def __init__(self, binary: str | Path | None = None, algo: str = "dcfr", timeout: float = 600.0):
        found = Path(binary) if binary else find_poker_solver()
        if not found or not found.exists():
            raise PokerSolverError(
                "poker_solver not found: set POKER_SOLVER_BIN (see scripts/build_poker_solver.sh)"
            )
        self.binary, self.algo, self.timeout = found, algo, timeout

    def solve(self, tree: RiverTree, target_exploit_pct: float = 0.1, max_iterations: int = 5120):
        """Solve to ``target_exploit_pct``, checking after 10, 20, 40, ... iterations."""
        config = to_config(tree)
        steps, n = [], 10
        while n < max_iterations:
            steps.append(n)
            n *= 2
        steps.append(max_iterations)
        with tempfile.TemporaryDirectory() as tmp:
            spot, out = Path(tmp) / "spot.json", Path(tmp) / "strategy.json"
            spot.write_text(json.dumps(config), encoding="utf-8")
            cmd = [str(self.binary), "--config", str(spot), "--algo", self.algo]
            cmd += ["--checkpoints", ",".join(map(str, steps)), "--dump-strategy", str(out)]
            cmd += ["--target-exp", repr(target_exploit_pct / 100 * config["pot"])]
            t = time.monotonic()
            run = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", timeout=self.timeout, check=False
            )
            wall = time.monotonic() - t
            if run.returncode or not out.exists():
                raise PokerSolverError(f"poker_solver failed ({run.returncode}): {run.stderr or run.stdout}")
            dump = json.loads(out.read_text(encoding="utf-8"))
        size = re.search(r"total=(\d+)", run.stdout)
        if not size or int(size[1]) != len(tree.nodes):
            raise PokerSolverError("poker_solver ignored the tree: build it with our patch")
        iters = re.search(r"iters=([\d,]+)", run.stdout)
        pct = re.search(r"\(% of pot\):([^|]+)", run.stdout)
        secs = re.search(r"Elapsed \(sec\):(.*)", run.stdout)
        if not (iters and pct and secs):
            raise PokerSolverError(f"cannot read poker_solver's output: {run.stdout}")
        return PokerSolverResult(
            self._strategy(tree, config, dump),
            float(pct[1].split()[-1].rstrip("%")),
            int(iters[1].split(",")[-1]),
            float(secs[1].split()[-1]),
            wall,
        )

    @staticmethod
    def _strategy(tree: RiverTree, config: dict, dump: dict) -> Strategy:
        keys = _node_keys(config)
        rows = []  # per player: our hand index -> row in the dump (it drops zero-weight hands)
        for p in (0, 1):
            theirs = {frozenset((h[:2], h[2:])): i for i, h in enumerate(dump["players"][p]["hands"])}
            rows.append([theirs.get(frozenset((h[:2], h[2:]))) for h in tree.hands[p]])
        out: Strategy = {}
        for i, node in enumerate(tree.nodes):
            if node.player < 0:
                continue
            table = np.array(dump["players"][node.player]["profile"][keys[i]]["strategy"], float)
            uniform = np.full(len(node.children), 1 / len(node.children))
            out[i] = np.stack([uniform if r is None else table[r] for r in rows[node.player]])
        return out


# ------------------------------------------------------------------ comparison
@dataclass
class RiverCheck:
    gtopen_claimed_pct: float
    gtopen: Evaluation
    other_claimed_pct: float
    other: Evaluation
    oop_swap: float  # value when GTOpen plays out of position against poker_solver
    ip_swap: float  # value when poker_solver plays out of position against GTOpen
    root_freq: dict[str, tuple[float, float]]  # action -> (GTOpen, poker_solver)
    other_result: PokerSolverResult

    def problems(self, tolerance_pct: float = 0.05) -> list[str]:
        """What does not add up; empty when the solves agree. ``tolerance_pct`` of the pot
        covers rounding (poker_solver keeps regrets in 32-bit floats)."""
        out = []
        for name, claimed, ev in (
            ("GTOpen", self.gtopen_claimed_pct, self.gtopen),
            ("poker_solver", self.other_claimed_pct, self.other),
        ):
            if abs(ev.exploit_pct - claimed) > tolerance_pct:
                out.append(f"{name} claims {claimed:.3f}% exploitability, measured {ev.exploit_pct:.3f}%")
        (a, b), (c, d) = self.gtopen.bracket, self.other.bracket
        slack = tolerance_pct / 100 * self.gtopen.pot
        if max(a, c) > min(b, d) + slack:
            out.append(f"game values cannot agree: [{a:.3f}, {b:.3f}] against [{c:.3f}, {d:.3f}] chips")
        return out


def check_river(solve: StreetSolve, solver: PokerSolver, target_exploit_pct: float = 0.1) -> RiverCheck:
    """Re-solve GTOpen's river spot with poker_solver and measure both answers."""
    tree, mine = from_street_solve(solve)
    if any(n.get("locked") for n in solve._cache.values()):  # every node was just read
        raise ValueError("poker_solver cannot lock an opponent's strategy: check an unlocked solve")
    ev = Evaluator(tree)
    theirs = solver.solve(tree, target_exploit_pct)
    f_mine, f_theirs = ev.frequencies(mine, 0), ev.frequencies(theirs.strategy, 0)
    return RiverCheck(
        float(solve.status["exploit_pct"]),
        ev.evaluate(mine),
        theirs.exploit_pct,
        ev.evaluate(theirs.strategy),
        ev.value(mine, theirs.strategy),
        ev.value(theirs.strategy, mine),
        {a: (float(x), float(y)) for a, x, y in zip(tree.nodes[0].actions, f_mine, f_theirs, strict=True)},
        replace(theirs, strategy={}),
    )

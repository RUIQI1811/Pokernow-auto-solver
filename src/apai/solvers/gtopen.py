"""Client for GTOpen's local HTTP server (gto-server).

GTOpen (Apache-2.0, https://github.com/MatthewPDingle/GTOpen) is the GTO
solver chosen in Phase 1. It runs as a separate local process; this module
only speaks its JSON API, so the solver can be upgraded or replaced without
touching the agents.

Two independent sessions live in one server:

* postflop: heads-up spot from the flop, turn or river (``build_spot``,
  ``solve``, ``node``);
* preflop: 2-9 player game (``preflop_build``, ``preflop_solve``,
  ``preflop_node``, ``preflop_export``).

Each server holds ONE session of each kind. Run one server per worker when
solving in parallel.

Tested against GTOpen 1.7.1 (commit cb52f9a68). Pin that commit with
``scripts/build_gtopen.sh``.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import shutil
import socket
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PINNED_COMMIT = "cb52f9a68a0181f35f0d8968aaa1373d88b6e4fd"


class GTOpenError(RuntimeError):
    pass


# --------------------------------------------------------------------- spots
@dataclass
class StreetSizes:
    """Bet sizes for one player on one street, in percent of the pot."""

    bet: list[float] = field(default_factory=list)
    raise_: list[float] = field(default_factory=list)
    donk: list[float] = field(default_factory=list)

    def to_json(self) -> dict[str, str]:
        fmt = lambda xs: ",".join(f"{x:g}" for x in xs)  # noqa: E731
        return {"bet": fmt(self.bet), "raise": fmt(self.raise_), "donk": fmt(self.donk)}


def default_sizes() -> list[StreetSizes]:
    """A small tree (one bet size, one raise size per street) for fast solves."""
    return [StreetSizes([33], [100]), StreetSizes([66], [100]), StreetSizes([75], [100])]


@dataclass
class PostflopSpot:
    board: str  # e.g. "QsJh2h" (flop), 4 or 5 cards for turn/river spots
    range_oop: str
    range_ip: str
    starting_pot: float
    effective_stack: float
    oop: list[StreetSizes] = field(default_factory=default_sizes)
    ip: list[StreetSizes] = field(default_factory=default_sizes)
    allin_threshold_pct: float = 85.0
    add_allin: bool = True
    max_raises: int = 3
    rake_pct: float = 0.0
    rake_cap: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "board": self.board,
            "range_oop": self.range_oop,
            "range_ip": self.range_ip,
            "starting_pot": self.starting_pot,
            "effective_stack": self.effective_stack,
            "rake_pct": self.rake_pct,
            "rake_cap": self.rake_cap,
            "allin_threshold": self.allin_threshold_pct,
            "add_allin": self.add_allin,
            "max_raises": self.max_raises,
            "oop": [s.to_json() for s in self.oop],
            "ip": [s.to_json() for s in self.ip],
        }


@dataclass
class PreflopGame:
    """GTOpen preflop game. Amounts are in big blinds."""

    positions: list[str]  # first to act preflop first, e.g. ["UTG", ..., "BTN", "SB", "BB"]
    stack_bb: float
    posts: list[float]  # blinds per position, e.g. [0, ..., 0.5, 1]
    open_raises: list[float] = field(default_factory=lambda: [2.5])
    raise_mults: list[float] = field(default_factory=lambda: [3.0])
    limp: bool = False
    max_raises: int = 4
    add_allin: bool = True
    allin_threshold: float = 0.4
    stacks_bb: list[float] | None = None

    @staticmethod
    def heads_up(stack_bb: float, **kw: Any) -> PreflopGame:
        kw.setdefault("limp", True)
        return PreflopGame(["SB", "BB"], stack_bb, [0.5, 1.0], **kw)

    @staticmethod
    def ring(n_players: int, stack_bb: float, **kw: Any) -> PreflopGame:
        """A 3-9 player cash game, positions from ``ring_positions``. Limps are on by
        default: the rule bots limp (station 40% of hands), and a limp the tree has no
        action for would send the whole hand to the rule fallback."""
        kw.setdefault("limp", True)
        pos = ring_positions(n_players)
        return PreflopGame(pos, stack_bb, [0.0] * (n_players - 2) + [0.5, 1.0], **kw)

    def to_json(self) -> dict[str, Any]:
        d = {
            "positions": self.positions,
            "stack": self.stack_bb,
            "posts": self.posts,
            "limp": self.limp,
            "open_raises": self.open_raises,
            "raise_mults": self.raise_mults,
            "max_raises": self.max_raises,
            "add_allin": self.add_allin,
            "allin_threshold": self.allin_threshold,
        }
        if self.stacks_bb is not None:
            d["stacks"] = self.stacks_bb
        return d


RING_POSITIONS = ["UTG", "UTG1", "UTG2", "LJ", "HJ", "CO", "BTN", "SB", "BB"]


def ring_positions(n_players: int) -> list[str]:
    """Preflop order (first to act first) for 3-9 players: 6 players are
    UTG, HJ, CO, BTN, SB, BB; 3 players BTN, SB, BB."""
    if not 3 <= n_players <= 9:
        raise ValueError("ring games have 3-9 players")
    if n_players == 6:
        return ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
    return RING_POSITIONS[-n_players:]


# -------------------------------------------------------------------- client
class GTOpenClient:
    """JSON over one kept-alive HTTP connection (a new connection per call costs a few
    milliseconds, which adds up when walking a tree node by node)."""

    def __init__(self, base_url: str = "http://127.0.0.1:3737", timeout: float = 600.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        u = urllib.parse.urlsplit(self.base)
        self._host, self._port = u.hostname or "127.0.0.1", u.port or 80
        self._conn: http.client.HTTPConnection | None = None
        # Called before the next build_spot when the last solve fell back to the CPU although
        # the server has a GPU (GTOpenServer sets it to restart the server). Not before: the
        # solved tree is still read node by node after the solve.
        self.on_gpu_lost = None
        self._gpu_lost = False
        # name of the preflop save the server holds (None: a game built by preflop_build);
        # LazyPreflop reloads its save when another game took the server's one preflop slot
        self.preflop_loaded: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_conn": None, "on_gpu_lost": None}

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json"}
        for attempt in (0, 1):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
            elif self._conn.sock is not None:
                self._conn.sock.settimeout(self.timeout)
            try:
                self._conn.request(method, path, body=data, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                # the server closed an idle kept-alive connection: reconnect once
                self.close()
                if attempt:
                    raise
                continue
            except BaseException:
                self.close()
                raise
            if resp.status >= 400:
                raise GTOpenError(f"{method} {path}: HTTP {resp.status}: {raw.decode(errors='replace')}")
            return json.loads(raw or b"null")
        raise AssertionError("unreachable")

    def version(self) -> dict[str, Any]:
        return self._call("GET", "/api/version")

    # ---------------------------------------------------------------- postflop
    def build_spot(self, spot: PostflopSpot) -> dict[str, Any]:
        if self._gpu_lost and self.on_gpu_lost is not None:
            self._gpu_lost = False
            self.on_gpu_lost()
        return self._call("POST", "/api/spot", spot.to_json())

    def solve(self, max_iterations: int = 1000, target_exploit_pct: float = 0.5, poll: float = 0.05) -> dict:
        self._call(
            "POST", "/api/solve", {"max_iterations": max_iterations, "target_exploit_pct": target_exploit_pct}
        )
        st = self._wait("/api/status", poll)
        if gpu_lost(st):
            self._gpu_lost = True
        return st

    def status(self) -> dict[str, Any]:
        return self._call("GET", "/api/status")

    def node(self, path: list[tuple[str, Any]]) -> dict[str, Any]:
        """``path``: ("action", index) and ("card", "7c") steps from the root."""
        steps = [
            {"type": "action", "index": v} if k == "action" else {"type": "card", "card": v} for k, v in path
        ]
        return self._call("POST", "/api/node", {"path": steps})

    # ---------------------------------------------------------------- preflop
    def preflop_build(self, game: PreflopGame) -> dict[str, Any]:
        self.preflop_loaded = None  # the server's preflop game is no longer a save
        return self._call("POST", "/api/preflop/spot", game.to_json())

    def preflop_solve(self, iterations: int = 3000, target_gap: float = 0.01, poll: float = 0.1) -> dict:
        self._call("POST", "/api/preflop/solve", {"iterations": iterations, "target_gap": target_gap})
        return self._wait("/api/preflop/status", poll)

    def preflop_node(self, path: list[int]) -> dict[str, Any]:
        return self._call("POST", "/api/preflop/node", {"path": path})

    def preflop_export(self, path: list[int]) -> dict[str, Any]:
        out = self._call("POST", "/api/preflop/export", {"path": path})
        return out.get("result", out)

    def preflop_estimate(self, game: PreflopGame) -> dict[str, Any]:
        """Tree size before a build: nodes, arena_mb, ok (fits the server's limits)."""
        return self._call("POST", "/api/preflop/estimate", game.to_json())

    def preflop_save(self, name: str) -> dict[str, Any]:
        """Save the solved preflop game as saves/preflop/<name>.gtop under the server's folder."""
        return self._call("POST", "/api/preflop/save", {"name": name})

    def preflop_load(self, name: str) -> dict[str, Any]:
        out = self._call("POST", "/api/preflop/load", {"name": name})
        self.preflop_loaded = name
        return out

    def preflop_session(self) -> dict[str, Any]:
        return self._call("GET", "/api/preflop/session")

    # ------------------------------------------------- three-player postflop (beta)
    def mw_build(
        self,
        board: str,
        ranges: list[str],
        pot: float,
        stacks: list[float],
        sizes: list[StreetSizes],
        max_raises: int = 1,
        add_allin: bool = False,
    ) -> dict[str, Any]:
        """A 3-way spot, ranges in postflop order. ``max_raises``: raises after the first bet."""
        rows = [{k: v for k, v in s.to_json().items() if k != "donk"} for s in sizes]
        body = {"board": board, "ranges": ranges, "starting_pot": pot, "stacks": stacks, "sizes": rows}
        return self._call("POST", "/api/mw/spot", {**body, "max_raises": max_raises, "add_allin": add_allin})

    def mw_solve(
        self, max_iterations: int = 100, target_exploit_pct: float = 0.5, poll: float = 0.05
    ) -> dict:
        body = {"max_iterations": max_iterations, "target_exploit_pct": target_exploit_pct}
        self._call("POST", "/api/mw/solve", body)
        return self._wait("/api/mw/status", poll)

    def mw_node(self, path: list[int | str], ev: bool = False) -> dict[str, Any]:
        """``path``: action indices and dealt cards from the root."""
        return self._call("POST", "/api/mw/node", {"path": path, "ev": ev})

    # ---------------------------------------------------------------- helpers
    def _wait(self, status_path: str, poll: float) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            st = self._call("GET", status_path)
            if st.get("state") == "error":  # three-player solves report failures this way
                raise GTOpenError(st.get("error") or "solve failed")
            if st.get("state") in ("done", "stopped"):
                if st.get("error"):
                    raise GTOpenError(st["error"])
                return st
            time.sleep(poll)
        raise GTOpenError(f"solve did not finish within {self.timeout}s")


def gpu_lost(status: dict[str, Any]) -> bool:
    """The solve ran on the CPU although the server has a GPU. Seen on Windows after a
    low-memory episode, or when a game holds the GPU as the server starts
    (CUDA_ERROR_ALREADY_MAPPED): the server never recovers on its own. A server that started
    while the GPU was busy can report gpu_available false, so a CUDA error in the note counts
    too; a machine with no CUDA device does not."""
    note = str(status.get("gpu_note") or "")
    if status.get("gpu") is not False or not note:
        return False
    return bool(status.get("gpu_available")) or "CUDA_ERROR" in note


# -------------------------------------------------------------------- server
def find_binary() -> Path | None:
    """GTOPEN_BIN, then GTOPEN_DIR/target/release/gto-server, then PATH."""
    if os.environ.get("GTOPEN_BIN"):
        return Path(os.environ["GTOPEN_BIN"])
    if os.environ.get("GTOPEN_DIR"):
        p = Path(os.environ["GTOPEN_DIR"]) / "target" / "release" / "gto-server"
        if p.exists():
            return p
    found = shutil.which("gto-server")
    return Path(found) if found else None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class GTOpenServer:
    """Starts gto-server on a free local port; use as a context manager.

    The server reads ``web/``, ``cache/`` and model files relative to its
    working directory, so it runs inside the GTOpen checkout.
    """

    def __init__(self, binary: str | Path | None = None, threads: int | None = None, port: int | None = None):
        self.binary = Path(binary) if binary else find_binary()
        if not self.binary or not self.binary.exists():
            raise GTOpenError(
                "gto-server not found: set GTOPEN_DIR or GTOPEN_BIN (see scripts/build_gtopen.sh)"
            )
        self.root = self.binary.parent.parent.parent  # <repo>/target/release/gto-server
        self.port = port or _free_port()
        self.threads = threads
        self.proc: subprocess.Popen | None = None
        self.client = GTOpenClient(f"http://127.0.0.1:{self.port}")
        self.client.on_gpu_lost = self.restart
        self.restarts = 0
        self._last_restart = -1e9
        self._warned = False

    def restart(self, min_gap: float = 600.0) -> None:
        """Restart the server (same port, same client), at most once per ``min_gap`` seconds."""
        now = time.monotonic()
        if now - self._last_restart < min_gap:
            if not self._warned:
                log.warning(
                    "gto-server is on the CPU again right after a restart (about 3 times slower): "
                    "is a game or another job holding the GPU?"
                )
                self._warned = True
            return
        self._last_restart, self._warned = now, False
        log.warning("gto-server fell back to the CPU: restarting it")
        self.stop()
        self.start()
        self.restarts += 1

    def start(self, wait: float = 30.0) -> GTOpenClient:
        env = dict(os.environ, PORT=str(self.port), GTOPEN_HOST="127.0.0.1")
        nvrtc = self.root / ".cuda-nvrtc" / "nvidia" / "cuda_nvrtc" / "bin"
        if nvrtc.is_dir():  # GTOpen's own copy on Windows; without it on PATH it solves on the CPU
            env["PATH"] = str(nvrtc) + os.pathsep + env.get("PATH", "")
        if self.threads:
            env["SOLVER_THREADS"] = str(self.threads)
        self.proc = subprocess.Popen(
            [str(self.binary)],
            cwd=self.root,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console flash on Windows
        )
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                self.client.version()
                return self.client
            except (OSError, GTOpenError):
                if self.proc.poll() is not None:
                    raise GTOpenError(f"gto-server exited with code {self.proc.returncode}") from None
                time.sleep(0.2)
        self.stop()
        raise GTOpenError("gto-server did not start")

    def stop(self) -> None:
        self.client.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self) -> GTOpenClient:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

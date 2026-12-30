"""Client for Poker Sharingan's local decision server (sharingan-serve).

Poker Sharingan (Apache-2.0, https://github.com/markokraemer/poker-sharingan) is an
unofficial Rust re-implementation of Pluribus with published 6-max 100bb strategy files.
We use it only as a sparring opponent in simulation. It runs as a separate process on
127.0.0.1; none of its code is copied here.

The server is stateless: each request carries our cards, the board and the public history.
Pin the commit with ``scripts/build_sharingan.sh``; setup is in docs/sparring-sharingan.md.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

PINNED_COMMIT = "6a11d9b4e44e4819ed5eacb53552118ed1374f1b"


class SharinganError(RuntimeError):
    """The server could not be started or reached."""


class SharinganRequestError(SharinganError):
    """The server answered, but refused or failed this one request."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code = status, code


class SharinganClient:
    def __init__(self, url: str = "http://127.0.0.1:8080", timeout: float = 60.0):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.timeout = u.hostname or "127.0.0.1", u.port or 80, timeout
        self._conn: http.client.HTTPConnection | None = None

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        for attempt in (0, 1):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self._conn.request(method, path, data, {"content-type": "application/json"})
                resp = self._conn.getresponse()
                raw = resp.read()
                break
            except (OSError, http.client.HTTPException) as e:
                self.close()
                # decisions have no side effects, so a dropped keep-alive is safe to retry
                if attempt or isinstance(e, TimeoutError):
                    raise SharinganError(f"sharingan-serve did not answer: {e!r}") from e
        out = json.loads(raw)
        if resp.status != 200:
            err = out.get("error", {})
            raise SharinganRequestError(resp.status, err.get("code", "?"), err.get("message", ""))
        return out

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/v1/health")

    def info(self) -> dict[str, Any]:
        return self._call("GET", "/v1/info")

    def act(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/v1/act", request)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def sharingan_root() -> Path | None:
    d = os.environ.get("SHARINGAN_DIR")
    return Path(d) if d else None


class SharinganServer:
    """Starts sharingan-serve on a free port of 127.0.0.1; use as a context manager.

    ``sizing`` must be the menu the blueprint was trained with (``local`` for B-local,
    ``medium`` for SHARINGAN-1/2): the wrong one plays garbage without any error.
    ``search`` turns on its real-time turn/river search (slow, off by default).
    """

    def __init__(
        self,
        blueprint: str | Path,
        sizing: str,
        buckets: str | Path | None = None,
        binary: str | Path | None = None,
        search: bool = False,
        search_threads: int = 4,
        budget_ms: int = 5000,
        max_stack_bb: float = 150,
    ):
        root = sharingan_root()
        if (binary is None or buckets is None) and root is None:
            raise SharinganError("set SHARINGAN_DIR (see scripts/build_sharingan.sh)")
        exe = ".exe" if os.name == "nt" else ""
        self.binary = Path(binary) if binary else root / "target" / "release" / f"sharingan-serve{exe}"
        self.buckets = Path(buckets) if buckets else root / "data" / "buckets-200"
        self.blueprint = Path(blueprint)
        for p in (self.binary, self.buckets, self.blueprint):
            if not p.exists():
                raise SharinganError(f"{p} not found (see docs/sparring-sharingan.md)")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.args = [
            *("--blueprint", str(self.blueprint)),
            *("--buckets", str(self.buckets)),
            *("--sizing", sizing),
            *("--bind", f"127.0.0.1:{self.port}"),  # upstream default is every interface
            "--no-auth",
            *("--rate-rps", "1000000", "--rate-burst", "1000000"),
            *("--search-threads", str(search_threads)),
            *("--budget-ms", str(budget_ms)),
            *("--max-stack-bb", str(max_stack_bb)),
            *([] if search else ["--no-search"]),
        ]
        self.proc: subprocess.Popen | None = None
        self.client = SharinganClient(f"http://127.0.0.1:{self.port}")

    def start(self, wait: float = 120.0) -> SharinganClient:
        # none of the caller's SHARINGAN_* settings may leak in: flags only
        env = {k: v for k, v in os.environ.items() if not k.startswith("SHARINGAN_")}
        env["SHARINGAN_LOG"] = "off"
        self.proc = subprocess.Popen(
            [str(self.binary), *self.args],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                self.client.health()
                return self.client
            except SharinganError:
                if self.proc.poll() is not None:
                    raise SharinganError(f"sharingan-serve exited with code {self.proc.returncode}") from None
                time.sleep(0.2)
        self.stop()
        raise SharinganError("sharingan-serve did not start")

    def stop(self) -> None:
        self.client.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self) -> SharinganClient:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

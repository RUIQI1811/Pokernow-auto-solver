"""Sparring opponent: a third-party Pluribus re-implementation (Poker Sharingan).

Simulation only. It is not used by the live server and it has no opponent model: it plays
its trained strategy (plus its own turn/river search when the server has it switched on).
Trained for 6 players at 100bb; other depths and heads-up are outside what it knows.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from typing import Any

from apai.core.types import Action, ActionKind, Observation
from apai.solvers.sharingan import SharinganClient, SharinganRequestError

MAX_PLAYERS = 6


def act_request(obs: Observation, seed: int) -> dict[str, Any]:
    """The observation as a sharingan-serve request. Only our own cards are in it."""
    put_in: Counter[int] = Counter()
    for a in obs.actions:
        put_in[a.seat] += a.amount
    history = []
    for a in obs.actions:
        entry: dict[str, Any] = {"seat": a.seat, "type": a.kind.value, "street": a.street.value}
        if a.kind not in (ActionKind.FOLD, ActionKind.CHECK):
            entry["to"] = a.to_amount
        history.append(entry)
    return {
        "hand_id": obs.hand_id,
        "small_blind": obs.small_blind,
        "big_blind": obs.big_blind,
        "button_seat": obs.button,
        "hero_seat": obs.seat,
        "hole_cards": list(obs.hole_cards),
        "board": list(obs.board),
        "players": [{"seat": p.seat, "stack_start": p.stack + put_in[p.seat]} for p in obs.players],
        "history": history,
        "options": {"seed": seed, "include_probs": False},
    }


class SharinganAgent:
    """Asks a running sharingan-serve for every decision.

    A request the server refuses is answered with check/fold and counted in
    ``stats["request_error"]``; a server that is gone raises, so a match cannot go on
    against a dead opponent. ``stats["fallback"]`` counts decisions the server itself could
    not take from its strategy; ``stats["empty_blueprint"]`` is the part of them where the
    strategy file had no entry.
    """

    def __init__(self, client: SharinganClient, name: str = "sharingan", seed: int = 0):
        self.client, self.name = client, name
        self.rng = random.Random(seed)
        self.stats: Counter[str] = Counter()

    def act(self, obs: Observation) -> Action:
        if len(obs.players) > MAX_PLAYERS:
            raise ValueError(f"sharingan plays at most {MAX_PLAYERS} players, got {len(obs.players)}")
        self.stats["decisions"] += 1
        t = time.monotonic()
        try:
            reply = self.client.act(act_request(obs, self.rng.getrandbits(48)))
        except SharinganRequestError:
            self.stats["request_error"] += 1
            return Action.check() if obs.legal.can_check else Action.fold()
        finally:
            self.stats["decide_seconds"] += time.monotonic() - t
        self.stats[reply["source"]] += 1
        if "empty distribution" in (reply.get("fallback_reason") or ""):
            self.stats["empty_blueprint"] += 1
        a = reply["action"]
        if a["type"] == "raise":
            return Action.raise_to(a["to"]) if obs.legal.facing_bet else Action.bet(a["to"])
        return {"fold": Action.fold, "check": Action.check, "call": Action.call}[a["type"]]()

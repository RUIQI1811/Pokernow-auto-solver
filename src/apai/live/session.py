"""The live loop: read the table, and on our turn ask the agent.

Two modes. ``suggest`` (the default) only reports what the agent would do;
``auto`` also clicks it. Auto must be switched on explicitly each run.

The loop acts at most once per decision point (hand, street, number of
actions so far), and only after the same reading has been seen
``stable_reads`` times in a row, so a half-drawn animation is never acted on.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal, Protocol

from apai.core.types import Action, ActionKind, LegalActions, Observation
from apai.live.snapshot import TableSnapshot
from apai.live.tracker import HandTracker

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Command:
    """A button press: fold, check, call, or raise to ``amount`` (street total)."""

    kind: Literal["fold", "check", "call", "raise"]
    amount: int | None = None
    all_in: bool = False


class SnapshotSource(Protocol):
    def read(self) -> TableSnapshot | None: ...


class Executor(Protocol):
    def press(self, command: Command, legal: LegalActions) -> None: ...


class Agent(Protocol):
    def act(self, obs: Observation) -> Action: ...


def to_command(action: Action, legal: LegalActions) -> Command:
    """Map an agent action to a legal button press."""
    k = action.kind
    if k is ActionKind.FOLD:
        return Command("check") if legal.can_check else Command("fold")
    if k is ActionKind.CHECK:
        return Command("check") if legal.can_check else Command("fold")
    if k is ActionKind.CALL:
        return Command("check") if legal.can_check else Command("call")
    if k in (ActionKind.BET, ActionKind.RAISE):
        if legal.max_raise_to is None:
            return Command("check") if legal.can_check else Command("call")
        assert action.amount is not None and legal.min_raise_to is not None
        to = max(legal.min_raise_to, min(action.amount, legal.max_raise_to))
        return Command("raise", to, all_in=to == legal.max_raise_to)
    raise ValueError(f"agent returned {action}")


class LiveSession:
    def __init__(
        self,
        source: SnapshotSource,
        executor: Executor,
        agent: Agent,
        mode: Literal["suggest", "auto"] = "suggest",
        stable_reads: int = 2,
        tracker: HandTracker | None = None,
    ) -> None:
        self.source = source
        self.executor = executor
        self.agent = agent
        self.mode = mode
        self.stable_reads = stable_reads
        self.tracker = tracker or HandTracker()
        self._last: TableSnapshot | None = None
        self._same = 0
        self._done: set[tuple] = set()
        self.decisions: list[tuple[Observation, Action, Command]] = []

    def step(self) -> Command | None:
        snap = self.source.read()
        if snap is None:
            return None
        if snap == self._last:
            self._same += 1
        else:
            for rec in self.tracker.update(snap):
                log.info("action %s", rec)
            self._last, self._same = snap, 1
        if snap.to_act != snap.my_seat or self._same < self.stable_reads:
            return None
        h = self.tracker.hand
        assert h is not None
        key = (h.hand_id, h.street, len(h.actions))
        if key in self._done:
            return None
        self._done.add(key)
        obs = self.tracker.observation(snap)
        action = self.agent.act(obs)
        cmd = to_command(action, obs.legal)
        self.decisions.append((obs, action, cmd))
        log.info("decision %s -> %s (%s mode)", action, cmd, self.mode)
        if self.mode == "auto":
            self.executor.press(cmd, obs.legal)
        else:
            print(
                f"[建议] {h.hand_id} {h.street.value}: {cmd.kind}" + (f" {cmd.amount}" if cmd.amount else "")
            )
        return cmd

    def run(self, poll_seconds: float = 0.25) -> None:
        while True:
            self.step()
            time.sleep(poll_seconds)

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
from collections.abc import Callable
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


def describe(cmd: Command, obs: Observation) -> str:
    """The suggestion in words, e.g. "加注到 6（3bb）"."""
    if cmd.kind == "fold":
        return "建议：弃牌"
    if cmd.kind == "check":
        return "建议：过牌"
    if cmd.kind == "call":
        return f"建议：跟注 {obs.legal.call_amount}"
    assert cmd.amount is not None
    word = "加注到" if obs.legal.facing_bet else "下注"
    bb = cmd.amount / obs.big_blind
    button = (
        "全下"
        if cmd.all_in
        else (pot_button(cmd.amount, obs.pot) if not obs.legal.facing_bet and obs.board else None)
    )
    return f"建议：{word} {cmd.amount}（{bb:g}bb" + (f"，点「{button}」" if button else "") + "）"


# PokerNow's bet buttons, as shares of the pot
_BUTTONS = ((0.5, "1/2 池"), (0.75, "3/4 池"), (1.0, "满池"))


def pot_button(amount: int, pot: int) -> str | None:
    """The PokerNow button that bets ``amount`` into ``pot``, if one does (a chip of slack)."""
    for share, name in _BUTTONS:
        if pot > 0 and abs(amount - share * pot) <= max(1.0, 0.03 * pot):
            return name
    return None


_KIND = {
    "fold": "弃牌",
    "check": "过牌",
    "call": "跟注",
    "bet": "下注",
    "raise": "加注到",
    "jam": "全下",
    "allin": "全下",
}


def mix_note(mix: list[tuple[str, int | None, float]] | None, pure: bool) -> str:
    """The solved mix behind a suggestion, e.g. "（下注 6：62% / 过牌：38%，按比例抽中）"."""
    if not mix:
        return ""
    parts = []
    for kind, amt, share in sorted(mix, key=lambda m: -m[2]):
        if share < 0.01:
            continue
        name = _KIND.get(kind, kind) + (f" {amt}" if amt is not None and kind not in ("jam", "allin") else "")
        parts.append(f"{name}：{share:.0%}")
    how = "最大概率直接选" if pure else "按比例抽中"
    return f"\n（{' / '.join(parts)}，{how}）"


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
        show: Callable[[str], None] = print,
    ) -> None:
        self.show = show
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
        try:
            action = self.agent.act(obs)
        except Exception:
            log.exception("agent failed at %s", key)
            self.show("求解出错，这一手请自己决定")
            return None
        cmd = to_command(action, obs.legal)
        self.decisions.append((obs, action, cmd))
        log.info("decision %s -> %s (%s mode)", action, cmd, self.mode)
        if self.mode == "auto":
            try:
                self.executor.press(cmd, obs.legal)
            except Exception:
                log.exception("press failed at %s: %s", key, cmd)
                self.show(describe(cmd, obs) + "（自动点击失败，请手动操作）")
                return None
            self.show(describe(cmd, obs).replace("建议", "已自动"))
        else:
            note = mix_note(getattr(self.agent, "last_mix", None), getattr(self.agent, "last_pure", False))
            self.show(describe(cmd, obs) + note)
        return cmd

    def run(self, poll_seconds: float = 0.25) -> None:
        while True:
            self.step()
            time.sleep(poll_seconds)

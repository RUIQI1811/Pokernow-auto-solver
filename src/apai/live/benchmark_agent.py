"""The current benchmark (offset GTO + beyond-tree handling) for live tables."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker, ramped_trust
from apai.core.types import HandHistory, Observation, Street
from apai.solvers.postflop import TREES

log = logging.getLogger(__name__)

TRUST = 0.3


class BenchmarkAgent:
    """Benchmark settings: trust 0.3, refresh 200, later_cards 0, flop base 20 / re-solve 30.

    The read is kept per opponent name. With ``reads_file`` every opponent's read is
    saved there after each hand and picked up again on the next run, so a restart or a
    new session against the same name continues where it stopped.

    ``first_read`` / ``trust_ramp``: early reads (see :class:`ReadTracker` and
    :class:`OffsetGtoAgent`); None keeps the benchmark's first read at ``refresh`` hands.
    ``trust_max`` / ``trust_max_hands``: trust keeps rising past the ramp (see
    :func:`~apai.agents.offset_gto.ramped_trust`); None stops at 0.3.
    ``by_size``: reads facing a bet kept per size faced (see :class:`ReadTracker`). Saved
    reads count only from hands observed with the same setting.
    ``pf_reads``: the opponent's preflop range from his preflop read (see
    :class:`OffsetGtoAgent`). ``pf_reads_aggr``: its aggression limits (same place).
    """

    def __init__(
        self,
        client,
        flop_library=None,
        refresh: int = 200,
        reads_file: Path | None = None,
        first_read: int | None = None,
        trust_ramp: int | None = None,
        pure_above: float | None = None,
        tree: str = "default",
        trust_max: float | None = None,
        trust_max_hands: int | None = None,
        by_size: bool = False,
        size_prior: float = 0.0,
        pf_reads: bool = False,
        pf_reads_aggr: tuple[float, float] | None = None,
    ) -> None:
        self.client, self.flop_library, self.refresh = client, flop_library, refresh
        self.first_read, self.trust_ramp = first_read, trust_ramp
        self.pure_above = pure_above
        self.tree = tree
        self.trust_max, self.trust_max_hands = trust_max, trust_max_hands
        self.by_size, self.size_prior = by_size, size_prior
        self.pf_reads = pf_reads
        self.pf_reads_aggr = pf_reads_aggr
        self.reads_file = Path(reads_file) if reads_file else None
        self.trackers: dict[str, ReadTracker] = {}
        self._saved: dict[str, dict] = {}
        if self.reads_file and self.reads_file.exists():
            try:
                self._saved = json.loads(self.reads_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.exception("could not read %s; starting without saved reads", self.reads_file)
        self.agent: OffsetGtoAgent | None = None
        self.opponent: str | None = None

    def tracker(self, name: str) -> ReadTracker:
        t = self.trackers.get(name)
        if t is None:
            t = ReadTracker(
                name,
                refresh=self.refresh,
                first_read=self.first_read,
                by_size=self.by_size,
                size_prior=self.size_prior,
            )
            if name in self._saved:
                t.restore(self._saved[name])
            self.trackers[name] = t
        return t

    def act(self, obs: Observation):
        if len(obs.players) != 2:
            raise ValueError("heads-up only for now")
        opp = obs.players[1 - obs.seat].name
        if self.agent is None:
            self.agent = OffsetGtoAgent(
                self.client,
                self.tracker(opp),
                trust=TRUST,
                later_cards=0,
                base_iterations={Street.FLOP: 20},
                resolve_iterations={Street.FLOP: 30},
                trust_ramp=self.trust_ramp,
                trust_max=self.trust_max,
                trust_max_hands=self.trust_max_hands,
                pf_reads=self.pf_reads,
                pf_reads_aggr=self.pf_reads_aggr,
                pure_above=self.pure_above,
                flop_tree=TREES[self.tree][0],
                later_tree=TREES[self.tree][1],
                flop_library=self.flop_library,
                name="apai",
            )
        if opp != self.opponent:
            self.opponent = opp
            self.agent.tracker = self.tracker(opp)
        return self.agent.act(obs)

    @property
    def last_mix(self):
        return self.agent.last_mix if self.agent else None

    @property
    def last_pure(self) -> bool:
        return bool(self.agent and self.agent.last_pure)

    def observe(self, hist: HandHistory) -> None:
        if self.opponent is None or self.opponent not in hist.players:
            return
        self.tracker(self.opponent).observe(hist)
        self._save()

    def _save(self) -> None:
        if not self.reads_file:
            return
        self._saved.update({name: t.state() for name, t in self.trackers.items()})
        tmp = self.reads_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._saved, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.reads_file)
        except OSError:
            log.exception("could not save reads to %s", self.reads_file)

    def status(self) -> str:
        """One line on the current opponent's read, for the userscript's idle line."""
        if self.opponent is None:
            return ""
        t = self.tracker(self.opponent)
        if t.version == 0:
            nxt = self.first_read or self.refresh
            return f"对 {self.opponent}：已记 {t.hands} 手，{nxt} 手后开始针对"
        trust = ramped_trust(TRUST, t.read_hands, self.trust_ramp, self.trust_max, self.trust_max_hands)
        return f"对 {self.opponent}：已记 {t.hands} 手，按 {t.read_hands} 手的判断针对（力度 {trust:.0%}）"

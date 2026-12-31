"""The current benchmark (offset GTO + beyond-tree handling) for live tables."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker, ramped_trust
from apai.agents.trained_gto import PlayerRead, TrainedGtoAgent, starting_depth
from apai.core.types import HandHistory, Observation, Street
from apai.modeling.trained_read import TrainedRead
from apai.solvers.postflop import TREES

log = logging.getLogger(__name__)

TRUST = 0.3
TRAINED_DEPTH = (40, 400)  # big blinds: the stacks the trained read was fitted on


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
    ``exact_size``: heads-up, answer the opponent's real bet size on the turn and river (see
    :class:`~apai.agents.gto_hu.HeadsUpGtoAgent`); not used with more players.
    ``fold_curve``: his fold share follows the bet size (see :class:`ReadTracker`).
    ``raise_reads``: his answers to raises are read apart from his answers to bets (same place).
    ``river_jam_guard``: heads-up, no thin river jams on the read's word (see
    :class:`~apai.agents.offset_gto.OffsetGtoAgent`); not used with more players.
    ``trained_read``: heads-up, answer the read trained on hands of people with this trust (see
    :class:`~apai.agents.trained_gto.TrainedGtoAgent`, docs/phase13-trained-read.md) when the smaller stack starts
    the hand inside ``TRAINED_DEPTH``. The counted read goes on in the background for all other hands. None: off.
    ``trained_ramp``: a new opponent gets plain GTO, and full trust is reached after this many of his hands.
    ``read_start``: "gto" takes a new opponent for a GTO player and trusts the read only as far as his own hands show that
    he is not one (docs/phase14-gto-start.md), whatever ``trained_ramp`` says; "people" for the average person.
    ``read_half_life``: see :class:`~apai.agents.trained_gto.PlayerRead`.
    ``multiway_search``: with three players on the flop, solve the street instead of using the
    multiway rule (docs/phase9-multiway-search.md).
    ``ring_saves``: GTOpen preflop save name per table size, e.g. ``ring{n}-100bb``; with
    more than two players dealt in, the 6-max agent with reads (docs/phase7-six-max.md,
    adopted 2026-12-17) plays from the save for that size. A size without a save gets no
    suggestion. None: heads-up only.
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
        ring_saves: str | None = None,
        exact_size: bool = False,
        fold_curve: bool = False,
        raise_reads: bool = False,
        multiway_search: bool = False,
        river_jam_guard: float | None = None,
        trained_read: float | None = None,
        trained_ramp: int | None = None,
        read_start: str = "people",
        read_half_life: int | None = None,
    ) -> None:
        self.client, self.flop_library, self.refresh = client, flop_library, refresh
        self.first_read, self.trust_ramp = first_read, trust_ramp
        self.pure_above = pure_above
        self.tree = tree
        self.trust_max, self.trust_max_hands = trust_max, trust_max_hands
        self.by_size, self.size_prior = by_size, size_prior
        self.pf_reads = pf_reads
        self.exact_size = exact_size
        self.fold_curve = fold_curve
        self.raise_reads = raise_reads
        self.multiway_search = multiway_search
        self.river_jam_guard = river_jam_guard
        self.trained_read, self.read_half_life = trained_read, read_half_life
        self.trained_ramp = None if read_start == "gto" else trained_ramp
        self.model = TrainedRead.starting_at(read_start) if trained_read else None
        self.trained_reads: dict[str, PlayerRead] = {}
        self.trained_agent: TrainedGtoAgent | None = None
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
        self.ring_saves = ring_saves
        self.ring_agents: dict[int, object] = {}  # table size -> RingOffsetGtoAgent
        self.current = None  # the agent that made the last decision
        self.me: str | None = None  # our own screen name at the table
        self.players = 2

    def tracker(self, name: str) -> ReadTracker:
        t = self.trackers.get(name)
        if t is None:
            t = ReadTracker(
                name,
                refresh=self.refresh,
                first_read=self.first_read,
                by_size=self.by_size,
                size_prior=self.size_prior,
                fold_curve=self.fold_curve,
                raise_reads=self.raise_reads,
            )
            if name in self._saved:
                t.restore(self._saved[name])
            self.trackers[name] = t
        return t

    def trained(self, name: str) -> PlayerRead:
        read = self.trained_reads.get(name)
        if read is None:
            read = self.trained_reads[name] = PlayerRead(name, self.model, self.read_half_life)
            if "trained" in self._saved.get(name, {}):
                read.restore(self._saved[name]["trained"])
        return read

    def act(self, obs: Observation):
        self.me = obs.me.name
        self.players = len(obs.players)
        if len(obs.players) != 2:
            self.current = self._ring(len(obs.players))
            return self.current.act(obs)
        opp = obs.players[1 - obs.seat].name
        if self.trained_read and TRAINED_DEPTH[0] <= starting_depth(obs) <= TRAINED_DEPTH[1]:
            self.opponent = opp
            self.current = self._trained_agent(opp)
            return self.current.act(obs)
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
                exact_size=self.exact_size,
                river_jam_guard=self.river_jam_guard,
                name="apai",
            )
        self.opponent = opp
        self.agent.tracker = self.tracker(opp)
        self.current = self.agent
        return self.agent.act(obs)

    def _trained_agent(self, opp: str) -> TrainedGtoAgent:
        if self.trained_agent is None:
            self.trained_agent = TrainedGtoAgent(
                self.client,
                self.trained(opp),
                trust=self.trained_read,
                trust_ramp=self.trained_ramp,
                pure_above=self.pure_above,
                flop_tree=TREES[self.tree][0],
                later_tree=TREES[self.tree][1],
                flop_library=self.flop_library,
                name="apai",
            )
        self.trained_agent.read = self.trained(opp)
        return self.trained_agent

    def _ring(self, n: int):
        if not self.ring_saves:
            raise ValueError("heads-up only (no --ring-saves)")
        if n not in self.ring_agents:
            from apai.agents.ring_gto import RingOffsetGtoAgent
            from apai.solvers.preflop import LazyPreflop

            name = self.ring_saves.format(n=n)
            try:
                preflop = LazyPreflop.load(self.client, name)
            except Exception:
                log.exception("no preflop save %s for a %d-player table", name, n)
                self.ring_agents[n] = None
            else:
                self.ring_agents[n] = RingOffsetGtoAgent(
                    self.client,
                    preflop,
                    refresh=self.refresh,
                    first_read=self.first_read,
                    multiway_search=self.multiway_search,
                    tracker_factory=self.tracker,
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
                    name="apai",
                )
        agent = self.ring_agents[n]
        if agent is None:
            raise ValueError(f"no preflop solution for {n} players")
        return agent

    @property
    def last_mix(self):
        return self.current.last_mix if self.current else None

    @property
    def last_pure(self) -> bool:
        return bool(self.current and self.current.last_pure)

    def observe(self, hist: HandHistory) -> None:
        if len(hist.players) > 2:
            # every opponent at a ring table (we need our own name: learned in act())
            if self.me is None or self.me not in hist.players:
                return
            for name in hist.players:
                if name != self.me:
                    self.tracker(name).observe(hist)
            self._save()
            return
        if self.opponent is None or self.opponent not in hist.players:
            return
        self.tracker(self.opponent).observe(hist)
        if self.trained_read:
            try:
                self.trained(self.opponent).observe(hist)
            except Exception:  # a hand read badly off the table must not stop the suggestions
                log.exception("the trained read skipped hand %s", hist.hand_id)
        self._save()

    def _save(self) -> None:
        if not self.reads_file:
            return
        for name, t in self.trackers.items():
            self._saved[name] = {**self._saved.get(name, {}), **t.state()}
        for name, read in self.trained_reads.items():
            self._saved.setdefault(name, {})["trained"] = read.state()
        tmp = self.reads_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._saved, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.reads_file)
        except OSError:
            log.exception("could not save reads to %s", self.reads_file)

    def status(self) -> str:
        """One line on the current opponent's read, for the userscript's idle line."""
        if self.players > 2:
            reads = [t for name, t in self.trackers.items() if name != self.me and t.version > 0]
            return f"{self.players} 人桌：{len(reads)} 位对手已有读数" if self.me else ""
        if self.opponent is None:
            return ""
        if self.current is not None and self.current is self.trained_agent:
            read = self.trained(self.opponent)
            trust = max(self.trained_agent.trust, self.trained_agent.range_trust)
            if trust == 0:
                why = "他打得接近 GTO，按 GTO 打" if read.model.starts_at_gto and read.hands >= 50 else ""
                return f"对 {self.opponent}：已记 {read.hands} 手，{why or '还不了解他，先按 GTO 打'}"
            return f"对 {self.opponent}：已记 {read.hands} 手，按他的牌针对（力度 {trust:.0%}）"
        t = self.tracker(self.opponent)
        if t.version == 0:
            nxt = self.first_read or self.refresh
            return f"对 {self.opponent}：已记 {t.hands} 手，{nxt} 手后开始针对"
        trust = ramped_trust(TRUST, t.read_hands, self.trust_ramp, self.trust_max, self.trust_max_hands)
        return f"对 {self.opponent}：已记 {t.hands} 手，按 {t.read_hands} 手的判断针对（力度 {trust:.0%}）"

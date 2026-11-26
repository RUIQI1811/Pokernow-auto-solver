"""Simulated player populations with known parameters, for testing opponent models.

Each member is a rule bot whose parameters are perturbed around one of the six
reference styles, so a model cannot simply memorise six fixed bots. Streams are
heads-up hands against random population members (a new opponent every
``segment`` hands), reduced to per-hand statistic counts of the target player,
computed from public hand histories only.
"""

from __future__ import annotations

import dataclasses
import random

from apai.agents import ARCHETYPES, RuleAgent
from apai.agents.rule_based import Archetype
from apai.env import TableConfig
from apai.env.table import Table
from apai.features import hand_events
from apai.features.decisions import decision_points
from apai.features.roles import role_decision_points

BASES = ["nit", "tag", "lag", "station", "maniac", "passive"]
PREFLOP = ["open_raise", "limp", "call_raise", "three_bet", "call_3bet", "four_bet"]

Stream = list[dict[str, list[int]]]  # per hand: {stat: [hits, chances]}


def make_population(n: int, seed: int, suffix: str = "_v2") -> list[dict]:
    """``suffix`` "" uses the original bots, "_v2" the table-size-aware ones."""
    rng = random.Random(seed)
    pop = []
    for i in range(n):
        base = BASES[i % len(BASES)]
        a = ARCHETYPES[base + suffix]
        ch = {f: min(0.95, getattr(a, f) * rng.lognormvariate(0, 0.3)) for f in PREFLOP}
        ch["three_bet"] = min(ch["three_bet"], ch["call_raise"])
        ch["four_bet"] = min(ch["four_bet"], ch["call_3bet"])
        ch["bluff"] = min(0.9, a.bluff * rng.lognormvariate(0, 0.3))
        ch["looseness"] = a.looseness + rng.gauss(0, 0.04)
        ch["value_equity"] = a.value_equity + rng.gauss(0, 0.04)
        if a.ref_players:
            ch["fold_pressure"] = a.fold_pressure * rng.lognormvariate(0, 0.15)
        style = dataclasses.replace(a, name=f"p{i:03d}", **ch)
        pop.append({"id": i, "base": base, "style": dataclasses.asdict(style)})
    return pop


def play_stream(args: tuple) -> dict:
    """``(i, pop, hands, seed[, switch_to, switch_at])``: hands of member ``i``.

    Returns per-hand statistic counts (``stream``) and decision points (``decisions``).

    With ``switch_to``, the player changes to member ``switch_to``'s parameters
    from hand ``switch_at`` on (a style change mid-session).
    """
    i, pop, hands, seed, *switch = args
    switch_to, switch_at = (switch + [None, None])[:2]
    rng = random.Random(seed)
    styles = [Archetype(**p["style"]) for p in pop]
    table = Table(TableConfig(n_players=2, starting_stack=200))
    me = RuleAgent(styles[i], name="me", seed=seed)
    stream: Stream = []
    decisions: list[list[tuple]] = []  # per hand: [(context, label)] of the target player
    role_decisions: list[list[tuple]] = []  # same decisions, role/situation contexts
    h = 0
    while h < hands:
        j = rng.choice([k for k in range(len(pop)) if k not in (i, switch_to)])
        opp = RuleAgent(styles[j], name="opp", seed=seed + 7919 * (h + 1))
        for _ in range(min(segment_len(), hands - h)):
            if switch_to is not None and h == switch_at:
                me.style = styles[switch_to]
            seats = [me, opp] if h % 2 == 0 else [opp, me]
            hist = table.play_hand(seats, deck_seed=seed * 100_003 + h, button=0)
            ev: dict[str, list[int]] = {}
            for e in hand_events(hist.public_view()):
                if e.player == "me":
                    c = ev.setdefault(e.stat, [0, 0])
                    c[0] += e.hit
                    c[1] += 1
            stream.append(ev)
            pub = hist.public_view()
            decisions.append([(ctx, lab) for who, ctx, lab in decision_points(pub) if who == "me"])
            role_decisions.append([(ctx, lab) for who, ctx, lab in role_decision_points(pub) if who == "me"])
            h += 1
    return {"id": i, "stream": stream, "decisions": decisions, "role_decisions": role_decisions}


def segment_len() -> int:
    return 50


def counts(stream: Stream, start: int = 0, stop: int | None = None) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for d in stream[start:stop]:
        for stat, (k, n) in d.items():
            c = out.setdefault(stat, [0, 0])
            c[0] += k
            c[1] += n
    return {stat: (c[0], c[1]) for stat, c in out.items()}

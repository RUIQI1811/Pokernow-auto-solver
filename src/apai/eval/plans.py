"""Matches that decide something, written down before they are played.

``gto_vs_bots.py`` and ``ring_vs_bots.py`` refuse a long run without its plan here, and the compare scripts
take the adoption rule from the plan, so it cannot be picked after seeing the numbers. Next match: add a
:class:`Plan`, commit it, then start the run with ``--plan <name>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

LONG_RUN = 200  # decks: from here on a run can decide something, so it needs a plan
V3 = tuple(f"{style}_v3" for style in ("nit", "tag", "lag", "station", "maniac", "passive"))
SMOKE_SEEDS = range(900, 1000)  # try-outs only; never in a plan
# decks of matches played before plans were kept here (heads-up); every seed N also uses N+1 to N+5, one per bot
OLDER_SEEDS = (0, 10, 20, 30)


class NoPlan(ValueError):
    pass


class Rule(Enum):
    """What B − A has to show before live play may change. The value is what the lower end of the 95%
    interval must reach, in bb/100; the mean must be above 0 in any case."""

    NOT_WORSE = -20.0
    BETTER = 0.0  # the idea came out of finished matches, or is expected to bring only a few bb/100


@dataclass(frozen=True)
class Plan:
    question: str
    seeds: tuple[int, ...]
    # arm A is live, arm B is live plus these flags of gto_vs_bots.py. None: an older match, see its doc
    change: str | None = None
    rule: Rule = Rule.NOT_WORSE
    bots: tuple[str, ...] = V3
    players: int = 2
    bots_per_seed: int = len(V3)  # fewer when the bots are split over the seeds
    same_decks_as: str | None = None  # the plan whose arm B, finished on the same seeds, is this one's A

    def arms(self) -> dict[str, list[str]]:
        """Flags of ``gto_vs_bots.py`` for each arm still to be played."""
        if self.change is None:
            raise NoPlan("this plan does not say what arm B changes")
        arms = {"A": ["--agent", "live"], "B": ["--agent", "live", *self.change.split()]}
        return {"B": arms["B"]} if self.same_decks_as else arms


PLANS = {
    "jam-guard": Plan("river jam guard against live before it", (40, 43), rule=Rule.BETTER, bots_per_seed=3),
    "trained-read": Plan("trained read against the counted read", (50, 60)),
}


def decks_of(seeds: tuple[int, ...], bots: int) -> set[int]:
    return {seed + k for seed in seeds for k in range(bots)}


def check_plans(plans: dict[str, Plan]) -> list[str]:
    """What is wrong with the plans; a heads-up deck decides only once, unless the plan says it pairs up."""
    problems = []
    used = dict.fromkeys(decks_of(OLDER_SEEDS, len(V3)), "an older match")
    for name, plan in plans.items():
        if plan.same_decks_as:
            if plans[plan.same_decks_as].seeds != plan.seeds:
                problems.append(f"{name}: not the seeds of {plan.same_decks_as}")
            continue
        if plan.players != 2:
            continue
        decks = decks_of(plan.seeds, plan.bots_per_seed)
        for deck in sorted(decks & (used.keys() | set(SMOKE_SEEDS))):
            problems.append(
                f"{name}: seed {deck} was used by {used.get(deck, 'smoke runs')}; {next_seeds(plans)}"
            )
        used |= dict.fromkeys(decks, name)
    return problems


def next_seeds(plans: dict[str, Plan] = PLANS) -> str:
    top = max(s for p in plans.values() for s in (*p.seeds, *OLDER_SEEDS))
    first = (top // 10 + 1) * 10
    return f"free seeds: {first}, {first + 10}"


def check_run(
    plan: str | None, decks: int, seed: int, bots: list[str], paired: bool, players: int = 2
) -> None:
    """Stop a long run that could not decide anything. ``paired``: hand seeds on and hands saved."""
    if plan is None:
        if decks >= LONG_RUN:
            raise NoPlan(
                f"{decks} decks without --plan: write the question, seeds and rule into PLANS in "
                f"src/apai/eval/plans.py before the run ({next_seeds()}). Try-outs: under {LONG_RUN} decks"
            )
        return
    if plan not in PLANS:
        raise NoPlan(f"--plan {plan} is not in PLANS (src/apai/eval/plans.py): {', '.join(PLANS)}")
    p = PLANS[plan]
    if players != p.players:
        raise NoPlan(f"{plan} is for {p.players} players")
    if seed not in p.seeds and seed not in SMOKE_SEEDS:
        raise NoPlan(f"seed {seed} is not in {plan}: {p.seeds}")
    if old := sorted({b for b in bots if not b.endswith("_v3")}):
        raise NoPlan(f"{', '.join(old)}: only the _v3 bots play like people; the others decide nothing")
    if not paired:
        raise NoPlan("a match that decides needs --hand-seeds and --save-hands, or its arms do not pair up")


def verdict(mean: float, ci95: float, rule: Rule = Rule.NOT_WORSE) -> dict:
    """The rule applied to B − A in bb/100."""
    low = round(float(mean - ci95), 2)
    met = bool(mean > 0 and (low > 0 if rule is Rule.BETTER else low >= rule.value))
    need = "whole interval > 0" if rule is Rule.BETTER else f"mean > 0 and lower end >= {rule.value:g}"
    return {
        "rule": need,
        "low": low,
        "met": met,
        "next": "ask Ruiqi before live changes, if nothing crashed" if met else "live stays as it is",
    }

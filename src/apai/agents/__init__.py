import re

from apai.agents.human_like import HumanAgent, human_styles
from apai.agents.rule_based import ARCHETYPES, Archetype, RuleAgent
from apai.agents.simple import CallingAgent, RandomAgent


def make_agent(spec: str, name: str | None = None, seed: int = 0):
    """'tag' / 'lag' / 'nit' / 'station' / 'maniac' / 'passive' / 'random' / 'caller',
    or a style with '_v2' (folds to bets) or '_v3' (fitted to people), or 'odd<n>' / 'shift<n>'
    (heads-up, random strange habits; shift: other ones every 250 hands)."""
    spec = spec.strip().lower()
    if spec == "random":
        return RandomAgent(name or "random", seed=seed)
    if spec == "caller":
        return CallingAgent(name or "caller")
    if spec in ARCHETYPES:
        return RuleAgent(spec, name=name, seed=seed)
    if spec in human_styles():
        return HumanAgent(spec, name=name, seed=seed)
    if odd := re.fullmatch(r"(odd|shift)(\d+)", spec):
        from apai.agents.odd import OddAgent  # needs numpy tables the others do without

        return OddAgent(int(odd[2]), name=name, seed=seed, shifts=odd[1] == "shift")
    raise ValueError(f"unknown agent {spec!r}")


__all__ = ["ARCHETYPES", "Archetype", "CallingAgent", "HumanAgent", "RandomAgent", "RuleAgent", "make_agent"]

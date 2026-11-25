from apai.agents.rule_based import ARCHETYPES, Archetype, RuleAgent
from apai.agents.simple import CallingAgent, RandomAgent


def make_agent(spec: str, name: str | None = None, seed: int = 0):
    """'tag' / 'lag' / 'nit' / 'station' / 'maniac' / 'passive' / 'random' / 'caller'."""
    spec = spec.strip().lower()
    if spec == "random":
        return RandomAgent(name or "random", seed=seed)
    if spec == "caller":
        return CallingAgent(name or "caller")
    if spec in ARCHETYPES:
        return RuleAgent(spec, name=name, seed=seed)
    raise ValueError(f"unknown agent {spec!r}")


__all__ = ["ARCHETYPES", "Archetype", "CallingAgent", "RandomAgent", "RuleAgent", "make_agent"]

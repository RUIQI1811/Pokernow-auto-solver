"""What live plays at a stack, as flags of ``scripts/gto_vs_bots.py``: the control arm ``--agent live``.

Taken from the parser of ``scripts/live_server.py``, so the control arm cannot fall behind live.
"""

from __future__ import annotations

import argparse

from apai.live.benchmark_agent import TRAINED_DEPTH, TRUST

# the same name and meaning in both scripts
SHARED = (
    "refresh first_read trust_ramp trust_max trust_max_hands size_buckets size_prior pf_reads pf_reads_aggr "
    "exact_size fold_curve raise_reads river_jam_guard tree"
).split()


def match_settings(live: argparse.Namespace, stack_bb: float) -> dict:
    """Live leaves out one thing in matches: ``pure_above`` only makes the advice steadier to read."""
    if live.trained_read and TRAINED_DEPTH[0] <= stack_bb <= TRAINED_DEPTH[1]:
        ramp = live.trained_ramp or None
        return {"agent": "trained", "trust": live.trained_read, "trust_ramp": ramp, "tree": live.tree}
    off = {"first_read", "trust_ramp", "trust_max", "river_jam_guard"}  # 0 means off there, None here
    given = {k: getattr(live, k) for k in SHARED}
    return {
        "agent": "offset",
        "trust": TRUST,
        "later_cards": 0,
        "offset_base_iters": "flop=20",
        "offset_resolve_iters": "flop=30",
        **{k: (v or None) if k in off else v for k, v in given.items()},
    }

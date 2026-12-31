"""What live plays. Ruiqi decides this, not a merge."""

import pytest

from apai.live.benchmark_agent import TRAINED_DEPTH, TRUST

# as Ruiqi approved it, last on 2026-12-31 (the trained read, and plain GTO against a new opponent)
APPROVED = {
    "refresh": 200,
    "first_read": 50,
    "trust_ramp": 200,
    "trust_max": 0.6,
    "trust_max_hands": 1000,
    "size_buckets": False,
    "size_prior": 0.0,
    "pf_reads": True,
    "pf_reads_aggr": "0.65,0.75",
    "exact_size": False,
    "fold_curve": False,
    "raise_reads": False,
    "river_jam_guard": 0.9,
    "trained_read": 0.75,
    "trained_ramp": 200,
    "pure_above": 0.8,
    "tree": "default",
    "ring_saves": "ring{n}-100bb",
    "multiway_search": True,
    "TRUST": 0.3,
    "TRAINED_DEPTH": (40, 400),
}
NOT_PLAY = {"port", "flop_library", "reads", "log"}


def test_live_plays_what_ruiqi_approved(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from live_server import parser

    now = {k: v for k, v in vars(parser().parse_args([])).items() if k not in NOT_PLAY}
    now |= {"TRUST": TRUST, "TRAINED_DEPTH": TRAINED_DEPTH}
    if now != APPROVED:
        diff = {
            k: (APPROVED.get(k), now.get(k)) for k in now.keys() | APPROVED if APPROVED.get(k) != now.get(k)
        }
        pytest.fail(
            f"live would play differently (approved, now): {diff}. A new option defaults to what live did before. "
            "A new default needs a passed match, a flag that turns it off, and Ruiqi's yes before the merge; "
            "then change APPROVED and its date"
        )

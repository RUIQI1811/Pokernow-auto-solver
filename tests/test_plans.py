"""Matches are planned before they run, and the plan decides what counts as passing (apai.eval.plans)."""

import runpy
from pathlib import Path

import pytest

from apai.eval.plans import PLANS, V3, NoPlan, Plan, Rule, check_plans, check_run, verdict

SCRIPTS = Path(__file__).parent.parent / "scripts"


def test_the_plans_do_not_decide_twice_on_the_same_decks():
    assert not check_plans(PLANS), "\n".join(check_plans(PLANS))


def test_used_seeds_are_found():
    old = {"old": Plan("?", (50, 60))}
    assert "seed 32 was used by an older match" in check_plans({"new": Plan("?", (32, 70))})[0]
    assert "seed 55 was used by old; free seeds: 70, 80" in check_plans(old | {"new": Plan("?", (55,))})[0]
    assert not check_plans(old | {"new": Plan("?", (50, 60), same_decks_as="old")})


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({}, None),
        ({"plan": None, "decks": 20, "bots": ["tag"], "paired": False}, None),  # a try-out
        ({"plan": None}, "without --plan"),
        ({"plan": "nope"}, "not in PLANS"),
        ({"seed": 70}, "seed 70 is not in trained-read"),
        ({"bots": ["tag_v2"]}, "only the _v3 bots"),
        ({"paired": False}, "--hand-seeds"),
        ({"players": 6}, "for 2 players"),
    ],
)
def test_long_runs_need_their_plan(change, says):
    run = {"plan": "trained-read", "decks": 500, "seed": 50, "bots": list(V3), "paired": True} | change
    if says is None:
        check_run(**run)
    else:
        with pytest.raises(NoPlan, match=says):
            check_run(**run)


@pytest.mark.parametrize(
    ("mean", "ci", "rule", "met"),
    [
        (16.9, 12.6, Rule.NOT_WORSE, True),  # the trained read
        (18.2, 31.3, Rule.NOT_WORSE, True),
        (5.0, 25.1, Rule.NOT_WORSE, False),
        (-1.9, 17.9, Rule.NOT_WORSE, False),  # size reads: the interval alone is not enough
        (11.9, 2.8, Rule.BETTER, True),
        (2.0, 2.0, Rule.BETTER, False),
    ],
)
def test_the_rule(mean, ci, rule, met):
    assert verdict(mean, ci, rule)["met"] is met


# ------------------------------------------------------------ --agent live is live
@pytest.fixture
def parse(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "gto_vs_bots.py"))["parse"]


TRAINED = "--agent trained --trust 0.75 --trust-ramp 200"
COUNTED = (
    "--agent offset --trust 0.3 --refresh 200 --later-cards 0 --offset-streets flop,turn,river "
    "--offset-base-iters flop=20 --offset-resolve-iters flop=30 --first-read 50 --trust-ramp 200 "
    "--trust-max 0.6 --trust-max-hands 1000 --pf-reads --pf-reads-aggr 0.65,0.75 --river-jam-guard 0.9"
)


@pytest.mark.parametrize(
    ("live", "same_as"),
    [
        ("", TRAINED),  # docs/phase13-trained-read.md, "Live switch"
        ("--stack 1000", f"--stack 1000 {COUNTED}"),
        ("--stack 60", f"--stack 60 {COUNTED}"),
        ("--trust 0.9", "--agent trained --trust 0.9 --trust-ramp 200"),  # an arm B: live with one change
    ],
)
def test_agent_live_is_the_control_arm(parse, live, same_as):
    assert vars(parse(["--agent", "live", *live.split()])) == vars(parse(same_as.split()))


def test_every_planned_arm_can_start(parse):
    for name, plan in PLANS.items():
        for flags in plan.arms().values() if plan.change is not None else ():
            parse(
                [
                    "--plan",
                    name,
                    "--seed",
                    str(plan.seeds[0]),
                    "--hand-seeds",
                    "--save-hands",
                    "--decks",
                    "500",
                    *flags,
                ]
            )


def test_the_bots_of_a_run_are_the_ones_fitted_to_people(parse):
    assert parse([]).opponents.split(",") == list(V3)
    with pytest.raises(SystemExit):
        parse(["--decks", "500"])

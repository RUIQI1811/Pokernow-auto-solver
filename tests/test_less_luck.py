"""Scoring without luck (apai.eval.luck): the bot's chances are its real ones, and luck does not move the score."""

import json
import random
from collections import Counter

import numpy as np
import pytest
from phevaluator import evaluate_cards
from test_compare_scripts import run

from apai.agents import make_agent
from apai.core.types import Action, ActionKind
from apai.env import Table, TableConfig
from apai.eval.card_tables import CARDS, COMBOS, against_random, combo, strengths
from apai.eval.luck import FOLD, PASSIVE, DeckScorer, ImpossibleAction, action_chances


def test_strengths_match_phevaluator():
    rng = random.Random(1)
    boards = np.array([rng.sample(range(52), 5) for _ in range(40)] + [[0, 4, 8, 12, 16], [0, 1, 2, 3, 51]])
    table = strengths(boards)
    win, tie = against_random(table)
    for b, board in enumerate(boards):
        hands = rng.sample(range(1326), 40)
        for h in hands:
            cards = [CARDS[c] for c in (*COMBOS[h], *board)]
            assert table[b, h] == (7463 - evaluate_cards(*cards) if len(set(cards)) == 7 else 0)
        h = next(h for h in hands if table[b, h])
        others = [k for k in range(1326) if table[b, k] and not {*COMBOS[k]} & {*COMBOS[h]}]
        assert win[b, h] == pytest.approx(sum(table[b, k] < table[b, h] for k in others) / len(others))
        assert tie[b, h] == pytest.approx(sum(table[b, k] == table[b, h] for k in others) / len(others))


class Scripted:
    """Plays a list of actions, then checks or folds; keeps the bot's views when it wraps one."""

    def __init__(self, name, plan=()):
        self.name, self.plan, self.views = name, list(plan), []

    def act(self, obs):
        self.views.append(obs)
        if self.plan:
            return self.plan.pop(0)
        return Action.check() if obs.legal.can_check else Action.fold()


def record(hist, index=0):
    actions = [[a.street.value, a.seat, a.kind.value, a.amount, a.to_amount, a.all_in] for a in hist.actions]
    return {
        "index": index,
        "players": hist.players,
        "button": hist.button,
        "hole_cards": {str(k): list(v) for k, v in hist.hole_cards.items()},
        "board": hist.board,
        "actions": actions,
        "payoffs": hist.payoffs,
    }


def play(me, him, button=0, deck=None, seed=None):
    return Table(TableConfig(n_players=2)).play_hand([me, him], button=button, deck=deck, deck_seed=seed)


def deck(mine, his, board):
    """Seat 0 (me) on the button: the big blind gets the first card."""
    used = [his[0], mine[0], his[1], mine[1]]
    burn = [c for c in CARDS if c not in {*used, *board}]
    dealt = used + [burn[0], *board[:3], burn[1], board[3], burn[2], board[4]]
    return dealt + [c for c in CARDS if c not in dealt]


BOARD = ["7s", "2h", "6d", "Kc", "3d"]
CALL, CHECK, BET = Action.call(), Action.check(), Action.bet


@pytest.mark.parametrize(
    ("style", "hole", "mine", "his"),
    [
        ("tag_v3", ("Ah", "Qh"), [Action.raise_to(6)], []),
        ("lag_v3", ("Qc", "8c"), [Action.raise_to(6), CHECK], [CALL, CHECK]),
        ("maniac_v3", ("Qc", "8c"), [CALL, CALL], [Action.raise_to(6)]),  # bluffs in more than all cases
        ("station_v3", ("7c", "8c"), [Action.raise_to(6), BET(9)], [CALL, CHECK]),
        ("tag_v3", ("Kd", "8c"), [Action.raise_to(6), CHECK, CHECK], [CALL, CHECK, CHECK]),
        ("nit_v3", ("Ac", "7d"), [Action.raise_to(6), Action.raise_to(30)], [CALL, BET(8)]),
        ("odd1", ("Kd", "8c"), [Action.raise_to(6), CHECK, BET(9)], [CALL, CHECK, CHECK]),
        ("shift2", ("7c", "8c"), [Action.raise_to(6)], [CALL]),
    ],
)
def test_chances_are_the_bots_own(style, hole, mine, his):
    bot, him, decision = make_agent(style, name=style, seed=1), Scripted(style, his), len(his)
    play(Scripted("gto", mine), him, deck=deck(["Td", "9d"], hole, BOARD))
    obs = him.views[decision]
    chances = action_chances(bot, obs, DeckScorer()._bot_sees(obs.board))
    assert np.allclose(sum(chances.values()), 1)
    n, seen = 1200, Counter()
    for _ in range(n):
        a = bot.act(obs)
        bet = a.kind in (ActionKind.BET, ActionKind.RAISE)
        seen[a.amount if bet else FOLD if a.kind is ActionKind.FOLD else PASSIVE] += 1
    assert set(seen) <= set(chances)
    for act, p in chances.items():
        p = p[combo(hole)]
        assert abs(seen[act] / n - p) < 4.5 * (p * (1 - p) / n) ** 0.5 + 1e-3, act


@pytest.mark.parametrize("streets", [0, 3])  # all-in before the flop, on the river
def test_an_all_in_scores_the_same_however_it_ends(streets):
    if streets:
        mine = [CALL, *[CHECK] * 2, BET(198)]
        his = [CHECK, *[CHECK] * 3]
    else:
        mine, his = [Action.raise_to(200)], []
    scores = []
    for answer, hole in ((Action.fold(), ("9c", "4c")), (CALL, ("Ac", "Ad")), (CALL, ("Kd", "Kh"))):
        cards = deck(["As", "Kh" if hole != ("Kd", "Kh") else "Ks"], hole, BOARD)
        hist = play(Scripted("gto", mine), Scripted("tag_v3", [*his, answer]), deck=cards)
        scores.append(DeckScorer().score(record(hist), make_agent("tag_v3", name="tag_v3")))
    fold, lost, _ = scores
    assert fold.won > 0 > lost.won
    assert fold.fair == pytest.approx(lost.fair)


def test_a_bot_that_shifts_is_scored_with_the_style_it_had():
    bot, me = make_agent("shift3", name="shift3", seed=1), make_agent("tag_v3", name="gto", seed=1)
    styles = set()
    for i in (0, 249, 250, 999):
        bot.new_hand(i)
        styles.add(bot.habits.seed)
        hist = Table(TableConfig(n_players=2)).play_hand([me, bot], button=1, deck_seed=i)
        fresh = make_agent("shift3", name="shift3")
        score = DeckScorer().score(record(hist, i), fresh)
        assert score.won == hist.payoffs[0] and fresh.habits.seed == bot.habits.seed
    assert len(styles) == 3


def test_an_action_the_bot_never_takes_is_refused():
    bot = make_agent("nit_v3", name="nit_v3")
    hist = play(
        Scripted("gto", [CALL]),
        Scripted("nit_v3", [Action.raise_to(173)]),
        deck=deck(["As", "Kh"], ("9c", "4c"), BOARD),
    )
    with pytest.raises(ImpossibleAction):
        DeckScorer().score(record(hist), bot)


def test_script_reports_both_scores(tmp_path, capsys):
    arms = []
    for tag, style in (("A", "tag"), ("B", "maniac")):  # any other agent stands in for ours
        bot, rows = make_agent("tag_v3", name="tag_v3", seed=3), []
        for i in range(8):
            me = make_agent(f"{style}_v3", name="gto", seed=i)
            bot.rng.seed(i)
            hist = Table(TableConfig(n_players=2)).play_hand(
                [me, bot] if i % 2 else [bot, me], button=i // 2 % 2, deck_seed=i // 2
            )
            rows.append(json.dumps(record(hist, i)))
        (tmp_path / f"{tag}.tag_v3.hands.jsonl").write_text("\n".join(rows), encoding="utf-8")
        settings = {"settings": {"seed": 0, "stack": 200}}
        (tmp_path / f"{tag}.json").write_text(json.dumps(settings), encoding="utf-8")
        arms += ["--arm", tag, f"s0={tmp_path / tag}"]
    out = run(
        "compare_less_luck.py",
        *arms,
        "--pairs",
        "B-A",
        "--opponents",
        "tag_v3",
        "--workers",
        2,
        capsys=capsys,
    )
    report = json.loads(out)
    assert report["decks"] == 4
    pooled = report["pairs"]["B-A"]["pooled"]
    assert set(pooled) == {"won", "less_luck"}
    assert pooled["less_luck"]["ci95"] < pooled["won"]["ci95"]


def test_a_planted_leak_is_found_and_chance_is_not(tmp_path, capsys):
    rng, scores = random.Random(0), []
    posts = [["preflop", 1, "post_bb", 2, 2, False], ["preflop", 0, "post_sb", 1, 1, False]]
    limp = [*posts, ["preflop", 0, "call", 1, 2, False], ["preflop", 1, "check", 0, 2, False]]
    plays = {
        "A": ([*posts, ["preflop", 0, "raise", 5, 6, False]], [*limp, ["flop", 0, "check", 0, 0, False]]),
        "B": ([*posts, ["preflop", 0, "call", 1, 2, False]], [*limp, ["flop", 0, "bet", 3, 3, False]]),
    }
    for seed in ("s0", "s10"):
        for arm, (preflop, flop) in plays.items():
            rows = []
            for i in range(200):
                actions = flop if i % 2 else preflop
                rows.append({"index": i, "players": ["gto", "tag_v3"], "button": 0, "actions": actions})
                leak = -5 if arm == "B" and i % 2 else 0
                score = {"seed": seed, "bot": "tag_v3", "index": i, "arm": arm}
                scores.append({**score, "less_luck": rng.gauss(leak, 5)})
            text = "\n".join(map(json.dumps, rows))
            (tmp_path / f"{arm}-{seed}.tag_v3.hands.jsonl").write_text(text, encoding="utf-8")
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(map(json.dumps, scores)), encoding="utf-8")
    out = run("diag_where.py", path, "--a", tmp_path / "A", "--b", tmp_path / "B", capsys=capsys)
    confirmed = [line for line in out.splitlines() if "CONFIRMED" in line]
    assert any(line.startswith("1 flop: check -> mid bet") for line in confirmed)
    assert not any("preflop" in line.split("  ")[0] for line in confirmed)

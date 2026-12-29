"""River replays (apai.eval.river_replay, compare_rivers.py): the arms differ in the river only."""

import json
import random
from collections import Counter

import pytest
from test_compare_scripts import SCRIPTS, run
from test_less_luck import record

from apai.agents import make_agent
from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.core.types import Action, Street
from apai.env import Table, TableConfig
from apai.eval.river_replay import ARMS, RiverReplays, TurnKeeper
from apai.solvers.gtopen import GTOpenClient


@pytest.fixture(autouse=True)
def scripts_import_each_other(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))


class Hero:
    """Calls and checks. On the river the arm without the read folds to every bet, the other calls."""

    name = "gto"

    def __init__(self, folds=False, n_cards=0):
        self.rng, self.folds, self.n_cards, self.kept, self.river_views = (
            random.Random(0),
            folds,
            n_cards,
            {},
            [],
        )

    def act(self, obs):
        if obs.street is Street.RIVER:
            self.river_views.append(obs)
            if self.n_cards:
                unseen = {f"{r}{s}" for r in "23456789TJQKA" for s in "cdhs"} - {
                    *obs.hole_cards,
                    *obs.board[:4],
                }
                self.kept = {c: ("", "") for c in sorted(unseen)[: self.n_cards + 2]}
            if self.folds and obs.legal.call_amount > 0:
                return Action.fold()
        return Action.call() if obs.legal.call_amount > 0 else Action.check()


def match(folder, decks=30, n_cards=3, folds="gto", arms=("live", "gto")):
    keeper, bot = Hero(n_cards=n_cards), make_agent("maniac_v3", name="maniac_v3", seed=0)
    replays = RiverReplays(keeper, bot, lambda extra: Hero(folds=ARMS[folds] == extra), arms)
    table, played, rivers = Table(TableConfig(n_players=2)), [], []
    for i in range(2 * decks):
        seats = [keeper, bot] if i % 2 == 0 else [bot, keeper]
        hist = table.play_hand(seats, deck_seed=i // 2, button=i // 2 % 2)
        rivers += [{"card": c, "arm": a, **record(h, i)} for c, a, h in replays.play(hist, str(i))]
        played.append(record(hist, i))
    settings = {"decks": decks, "stack": 200, "opponents": "maniac_v3"}
    (folder / "T.json").write_text(json.dumps({"settings": settings}), encoding="utf-8")
    for kind, rows in (("hands", played), ("rivers", rivers)):
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (folder / f"T.maniac_v3.{kind}.jsonl").write_text(text, encoding="utf-8")
    return played, rivers


def test_replays_share_everything_but_the_river(tmp_path):
    played, rivers = match(tmp_path)
    reached = [h for h in played if any(a[0] == "river" for a in h["actions"])]
    assert reached and Counter(r["index"] for r in rivers) == {h["index"]: 6 for h in reached}
    by_index = {h["index"]: h for h in played}
    for live, gto in zip(rivers[::2], rivers[1::2], strict=True):
        assert (live["arm"], gto["arm"]) == ("live", "gto") and live["card"] == gto["card"]
        for r in (live, gto):
            h = by_index[r["index"]]
            assert r["hole_cards"] == h["hole_cards"] and r["board"] == [*h["board"][:4], r["card"]]
            assert r["card"] not in sum(h["hole_cards"].values(), [])
            early = [a for a in h["actions"] if a[0] != "river"]
            assert r["actions"][: len(early)] == early
        # the bot answers the same way until the arms part
        k = next(
            (i for i, (a, b) in enumerate(zip(live["actions"], gto["actions"], strict=False)) if a != b), None
        )
        assert k is None or live["actions"][k][1] == live["players"].index("gto")


def test_compare_rivers_finds_a_planted_leak(tmp_path, capsys):
    # folding every river to a bot that bluffs a lot costs chips, whichever arm does it
    match(tmp_path, decks=40)
    args = ("--opponents", "maniac_v3", "--workers", "2", f"s0={tmp_path / 'T'}")
    r = json.loads(run("compare_rivers.py", *args, capsys=capsys))["gto-live"]["pooled"]
    assert r["hands"] and r["differ"] and r["less_luck"]["mean"] + r["less_luck"]["ci95"] < 0
    match(tmp_path, decks=40, folds="live")
    back = json.loads(run("compare_rivers.py", *args, capsys=capsys))["gto-live"]["pooled"]
    assert back["less_luck"]["mean"] == -r["less_luck"]["mean"]


def test_three_arms_are_compared_in_pairs_and_the_diagnosis_still_works(tmp_path, capsys):
    match(tmp_path, arms=("live", "gto", "guard"))  # gto folds; live and guard are the same player
    args = ("--from-deck", 5, "--workers", 1)
    # no --opponents: a run counts for the bots it was played against
    out = run(
        "compare_rivers.py", "--pairs", "guard-live,guard-gto,gto-live", *args, f"s0={tmp_path / 'T'}",
        capsys=capsys,
    )  # fmt: skip
    r = {pair: v["pooled"] for pair, v in json.loads(out).items() if pair != "decks"}
    assert r["guard-live"]["differ"] == 0 and r["guard-live"]["less_luck"]["mean"] == 0
    assert r["guard-gto"]["less_luck"]["mean"] == -r["gto-live"]["less_luck"]["mean"] != 0
    report = tmp_path / "diag.json"
    run("diag_river_read.py", "--replays", "--bots", "maniac_v3", *args, "--out", report, tmp_path / "T",
        capsys=capsys)  # fmt: skip
    assert json.loads(report.read_text(encoding="utf-8"))["maniac_v3"]["costs"]


def test_compare_rivers_refuses_an_unfinished_run_and_drops_stale_rows(tmp_path, capsys):
    played, rivers = match(tmp_path)
    args = ("--opponents", "maniac_v3", "--workers", "1", f"s0={tmp_path / 'T'}")
    path = tmp_path / "T.maniac_v3.rivers.jsonl"
    whole = run("compare_rivers.py", *args, capsys=capsys)
    # a hand written before a crash that then went another way on the turn
    stale = json.loads(json.dumps(rivers[0])) | {"board": ["2c", *rivers[0]["board"][1:]]}
    path.write_text(json.dumps(stale) + "\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert run("compare_rivers.py", *args, capsys=capsys) == whole
    path.write_text("".join(json.dumps(r) + "\n" for r in rivers[:-1]), encoding="utf-8")
    assert "lacks an arm" in run("compare_rivers.py", *args, capsys=capsys)
    hands = tmp_path / "T.maniac_v3.hands.jsonl"
    hands.write_text("".join(json.dumps(h) + "\n" for h in played[:-1]), encoding="utf-8")
    assert "unfinished" in run("compare_rivers.py", *args, capsys=capsys)


def test_turn_keeper_notes_ranges_only_with_a_read_and_not_for_its_own_cards(monkeypatch):
    class Solve:
        def ranges_after(self, path, board):
            return path[-1][1], board[-1]

    class Tracker:
        read = None

        def targets(self):
            return self.read

    monkeypatch.setattr(HeadsUpGtoAgent, "_ranges_from_previous_street", lambda self, obs, board: ("o", "i"))
    tracker = Tracker()
    agent = TurnKeeper(GTOpenClient("http://127.0.0.1:9"), tracker, n_cards=4)
    agent._solve = Solve()
    monkeypatch.setattr(agent, "_replay", lambda obs, street, solve: ())
    obs = type("Obs", (), {"street": Street.RIVER, "hole_cards": ("As", "Kd")})()
    board = ["2c", "7d", "9h", "Js", "3c"]
    assert agent._ranges_from_previous_street(obs, board) == ("o", "i") and agent.kept == {}
    tracker.read = lambda *a: None
    assert agent._ranges_from_previous_street(obs, board) == ("o", "i")
    assert len(agent.kept) == 6 and not {"As", "Kd", "2c", "7d", "9h", "Js"} & agent.kept.keys()
    assert all(v == (c, c) for c, v in agent.kept.items())


def test_diag_river_read_explains_the_whole_difference(tmp_path, capsys):
    match(tmp_path, decks=40)
    args = ("--from-deck", 25, "--workers", 2)
    report = tmp_path / "diag.json"
    run(
        "diag_river_read.py",
        "--replays",
        "--bots",
        "maniac_v3",
        *args,
        "--out",
        report,
        tmp_path / "T",
        capsys=capsys,
    )
    r = json.loads(report.read_text(encoding="utf-8"))["maniac_v3"]
    whole = run("compare_rivers.py", "--opponents", "maniac_v3", *args, f"s0={tmp_path / 'T'}", capsys=capsys)
    expected = json.loads(whole)["gto-live"]["pooled"]["less_luck"]["mean"]
    for cut in r["costs"].values():
        assert sum(g["bb100"] for g in cut.values()) == pytest.approx(-expected, abs=0.1)
    assert r["shares"]
    for row in r["shares"]:
        assert sum(row["read"]) == pytest.approx(1, abs=0.01) and sum(row["real"]) == pytest.approx(
            1, abs=0.01
        )

"""The compare scripts refuse arms that are not a fair pair (apai.eval.pairing)."""

import json
import runpy
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


def run(script: str, *args, capsys) -> str:
    """The script's output, or the message it stopped with."""
    argv, sys.argv = sys.argv, [script, *map(str, args)]
    try:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    except SystemExit as e:
        return f"stopped: {e}"
    finally:
        sys.argv = argv
    return capsys.readouterr().out


def heads_up_run(folder, tag, win, hands=20, cards="AsAd", **settings):
    rows = [
        {
            "index": i,
            "players": ["gto", "nit"],
            "hole_cards": {"0": cards, "1": "KsKd"},
            "actions": [["flop", 0, "bet", 100, 100, False]],
            "payoffs": [win + i % 3, -win - i % 3],
        }
        for i in range(hands)
    ]
    text = "\n".join(json.dumps(r) for r in rows)
    (folder / f"{tag}.nit.hands.jsonl").write_text(text, encoding="utf-8")
    report = {"settings": {"seed": 0, "stack": 200, "hand_seeds": True, "human_v3": "x", **settings}}
    (folder / f"{tag}.json").write_text(json.dumps(report), encoding="utf-8")
    return f"s0={folder / tag}"


@pytest.mark.parametrize(
    ("b", "extra", "says"),
    [
        ({}, [], None),
        ({"tree": "multi"}, [], None),  # the change under test
        ({"cards": "2c2d"}, [], "different cards"),
        ({"stack": 400}, [], "stack 200 vs 400"),
        ({"hand_seeds": False}, [], "hand_seeds True vs False"),
        ({"human_v3": "new numbers"}, [], "human_v3"),
        ({"hands": 14}, [], "A has 20, B has 14"),
        ({"hands": 14}, ["--allow-partial"], None),
    ],
)
def test_compare_runs(tmp_path, capsys, b, extra, says):
    arms = ["--a", heads_up_run(tmp_path, "A", 1), "--b", heads_up_run(tmp_path, "B", 3, **b)]
    out = run(
        "compare_runs.py",
        *arms,
        "--opponents",
        "nit",
        "--from-deck",
        0,
        "--bootstrap",
        50,
        *extra,
        capsys=capsys,
    )
    if says:
        assert out.startswith("stopped") and says in out
    else:
        assert json.loads(out)["pooled"]["mean"] == 100.0  # 2 chips a hand = 1bb
        assert ("early" in str(json.loads(out)["decision"])) == ("--allow-partial" in extra)


def ring_run(folder, tag, win, decks=10, bots=("tag", "lag"), lineups=("mixed",), **settings):
    chips = [win + i % 3 for i in range(3 * decks)]
    report = {
        "settings": {"seed": 0, "stack": 200, "no_hand_seeds": False, **settings},
        "lineups": [{"lineup": x, "bots": list(bots), "hero_chips_per_hand": chips} for x in lineups],
    }
    path = folder / f"{tag}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("b", "extra", "says"),
    [
        ({}, [], None),
        ({"seed": 1}, [], "seed 0 vs 1"),
        ({"bots": ("tag_v2", "lag_v2")}, [], "other bots"),
        ({"bots": ("tag_v2", "lag_v2")}, ["--allow-partial"], "other bots"),
        ({"decks": 7}, [], "A has 10, B has 7"),
        ({"decks": 7}, ["--allow-partial"], None),
        ({"lineups": ("mixed", "soft")}, [], "lineups: A has 1, B has 2"),
    ],
)
def test_compare_ring(tmp_path, capsys, b, extra, says):
    a, b = ring_run(tmp_path, "A", 1), ring_run(tmp_path, "B", 3, **b)
    out = run("compare_ring.py", a, b, "--boot", 50, *extra, capsys=capsys)
    if says:
        assert out.startswith("stopped") and says in out
    else:
        assert "pooled B − A   +100.0" in out

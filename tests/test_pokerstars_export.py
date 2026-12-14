from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from apai.data.pokerstars import _eastern, append_new_hands, convert_log

SAMPLE = Path(__file__).parent / "fixtures" / "pokernow_sample_log.csv"

ALLIN_ROWS = [
    '-- starting hand #1 (id: abc1)  No Limit Texas Hold\'em (dealer: ""rich @ r1"") --',
    'Player stacks: #1 ""rich @ r1"" (200) | #5 ""br @ b2"" (300)',
    "Your hand is Ah, 10d",
    '""rich @ r1"" posts a small blind of 1',
    '""br @ b2"" posts a big blind of 2',
    '""rich @ r1"" raises to 6',
    '""br @ b2"" raises to 20',
    '""rich @ r1"" raises to 200 and go all in',
    '""br @ b2"" calls 200',
    "Flop:  [2h, 5c, 9d]",
    "Turn: 2h, 5c, 9d [Kd]",
    "River: 2h, 5c, 9d, Kd [3s]",
    '""rich @ r1"" shows a Ah, 10d.',
    '""br @ b2"" shows a Kc, Ks.',
    '""br @ b2"" collected 400 from pot with Three of a Kind, K\'s (combination: Kc, Ks, Kd, 9d, 5c)',
    "-- ending hand #1 --",
    '-- starting hand #2 (id: abc2)  No Limit Texas Hold\'em (dealer: ""br @ b2"") --',
    'Player stacks: #1 ""rich @ r1"" (200) | #5 ""br @ b2"" (100)',
    '""br @ b2"" posts a small blind of 1',
]


def _write_log(tmp_path: Path, rows: list[str], name="poker_now_log_g123.csv") -> Path:
    t0 = datetime(2026, 7, 1, 3, 0, 0)
    lines = ['"entry","at","order"']
    for i, r in enumerate(rows):
        at = (t0 + timedelta(seconds=5 * i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        lines.append(f'"{r}","{at}","{1000 + i}"')
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_sample_log_converts_plain_hands_only():
    r = convert_log(SAMPLE)
    assert len(r.hands) == 2
    assert r.skipped["straddle"] == 1 and r.skipped["bomb pot / double board / run it twice"] == 2
    h = r.hands[1]
    assert "Hold'em No Limit ($5/$10 USD)" in h
    assert "Dealt to Alice [Ah Kd]" in h
    assert "Alice: raises $20 to $30" in h and "Bob: raises $60 to $90" in h
    assert "Alice: calls $60" in h
    assert "*** FLOP *** [Kh 7d 2s]" in h and "Bob: bets $100" in h
    assert "Uncalled bet ($100) returned to Bob" in h
    assert "Total pot $195 | Rake $0" in h
    assert "Seat 2: Bob (button) collected ($195)" in h


def test_allin_runout_showdown_and_unfinished_hand(tmp_path):
    r = convert_log(_write_log(tmp_path, ALLIN_ROWS), hero="rich")
    assert r.skipped["unfinished (written on a later download)"] == 1
    (h,) = r.hands
    assert "Table 'PokerNow g123' 2-max Seat #1 is the button" in h
    assert "Dealt to rich [Ah Td]" in h
    assert "rich: raises $180 to $200 and is all-in" in h
    assert "br: calls $180" in h
    flop, turn, river, sd = (h.index(s) for s in ("*** FLOP", "*** TURN", "*** RIVER", "*** SHOW DOWN"))
    assert flop < turn < river < sd
    assert "br: shows [Kc Ks]" in h and "br collected $400 from pot" in h
    assert "Seat 1: rich (button) (small blind) showed [Ah Td] and lost" in h
    assert "2026/06/30 23:00:00 ET" in h  # 03:00 UTC in July is 23:00 EDT the day before


def test_append_only_adds_new_hands(tmp_path):
    log = _write_log(tmp_path, ALLIN_ROWS)
    out = tmp_path / "out" / "pokernow_g123.txt"
    assert append_new_hands(convert_log(log), out) == 1
    assert append_new_hands(convert_log(log), out) == 0
    assert out.read_text(encoding="utf-8").count("PokerStars Hand #") == 1


def test_unknown_hero_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        convert_log(_write_log(tmp_path, ALLIN_ROWS), hero="nobody")


def test_eastern_time_switches_with_dst():
    assert _eastern(datetime(2026, 1, 15, 12, 0, tzinfo=UTC)).hour == 7
    assert _eastern(datetime(2026, 7, 15, 12, 0, tzinfo=UTC)).hour == 8
    assert _eastern(datetime(2026, 3, 8, 6, 59, tzinfo=UTC)).hour == 1  # still EST
    assert _eastern(datetime(2026, 3, 8, 7, 0, tzinfo=UTC)).hour == 3  # EDT


def _replay_stacks(text: str) -> list[tuple[dict[str, int], dict[str, int]]]:
    """Replay PokerStars text with PokerKit's own parser: (start, end) stack per player."""
    import warnings

    from pokerkit import PokerStarsParser

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for hh in PokerStarsParser()(text, parse_value=int, error_status=True):
            state = list(hh)[-1]
            assert not state.status  # the hand ran to its end
            out.append(
                (
                    dict(zip(hh.players, hh.starting_stacks, strict=True)),
                    dict(zip(hh.players, state.stacks, strict=True)),
                )
            )
    return out


def test_pokerkit_replays_every_hand_to_the_pokernow_result(tmp_path):
    from apai.data import load_pokernow_log

    for log in (SAMPLE, _write_log(tmp_path, ALLIN_ROWS)):
        text = "\n\n\n".join(convert_log(log).hands)
        replays = _replay_stacks(text)
        pn = [h for h in load_pokernow_log(log).hands if h.hand_id != "abc2"]  # abc2 never ended
        assert len(replays) == len(pn) == len(convert_log(log).hands)
        for (start, end), h in zip(replays, pn, strict=True):
            for seat, name in enumerate(h.players):
                short = name.split(" @ ")[0]
                assert end[short] - start[short] == h.payoffs[seat]

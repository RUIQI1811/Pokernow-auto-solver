from pathlib import Path

from apai.core.types import ActionKind
from apai.data import load_pokernow_log
from apai.features import hand_events

SAMPLE = Path(__file__).parent / "fixtures" / "pokernow_sample_log.csv"  # from pokernow-live-tracker (MIT)


def test_sample_log_imports_plain_hands_and_skips_the_rest():
    r = load_pokernow_log(SAMPLE)
    assert len(r.hands) == 2
    assert r.skipped["straddle"] == 1 and r.skipped["bomb pot / double board / run it twice"] == 2
    for h in r.hands:
        assert sum(h.payoffs) == 0
        assert h.small_blind == 5 and h.big_blind == 10
        # only shown cards survive; the exporter's own "Your hand is" cards are dropped
        assert set(h.hole_cards) == set(h.shown)
        assert h.actions[0].kind is ActionKind.POST_SB and h.actions[1].kind is ActionKind.POST_BB


def test_imported_hands_give_expected_stats():
    h = load_pokernow_log(SAMPLE).hands[1]
    ev = {(e.player.split(" @")[0], e.stat): e.hit for e in hand_events(h)}
    assert ev[("Alice", "open@CO")] is True
    assert ev[("Bob", "three_bet@BTN")] is True
    assert ev[("Alice", "fold_to_3bet@CO")] is False  # called the 3-bet
    assert ev[("Bob", "cbet_flop")] is True and ev[("Alice", "fold_to_cbet_flop")] is True

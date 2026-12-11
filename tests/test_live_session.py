from test_live_tracker import ME, VIL, snap

from apai.core.types import Action
from apai.live.session import Command, LiveSession, to_command
from apai.live.tracker import HandTracker


class Script:
    def __init__(self, snaps):
        self.snaps = list(snaps)

    def read(self):
        return self.snaps.pop(0) if self.snaps else None


class Recorder:
    def __init__(self):
        self.pressed = []

    def press(self, cmd, legal):
        self.pressed.append(cmd)


class Raiser:
    def act(self, obs):
        return Action.raise_to(10_000)


def test_acts_once_after_stable_reading_and_clamps():
    s0 = snap(199, 1, 198, 2, ME)
    ex = Recorder()
    sess = LiveSession(Script([s0, s0, s0, s0]), ex, Raiser(), mode="auto")
    for _ in range(4):
        sess.step()
    assert ex.pressed == [Command("raise", 200, all_in=True)]


def test_suggest_mode_never_presses():
    s0 = snap(199, 1, 198, 2, ME)
    ex = Recorder()
    sess = LiveSession(Script([s0, s0]), ex, Raiser())
    sess.step()
    sess.step()
    assert ex.pressed == [] and len(sess.decisions) == 1


def test_waits_for_our_turn():
    s1 = snap(194, 6, 198, 2, VIL)
    t = HandTracker()
    t.update(snap(199, 1, 198, 2, ME))
    ex = Recorder()
    sess = LiveSession(Script([s1, s1, s1]), ex, Raiser(), mode="auto", tracker=t)
    for _ in range(3):
        sess.step()
    assert ex.pressed == []


def test_to_command_check_instead_of_fold():
    t = HandTracker()
    t.update(snap(198, 2, 198, 2, VIL))  # limped pot, BB to act
    legal = t.legal(t.seat_of_chair(VIL))
    assert to_command(Action.fold(), legal) == Command("check")


def test_mix_note_lists_the_solved_shares():
    from apai.live.session import mix_note

    mix = [("check", None, 0.38), ("bet", 6, 0.62), ("bet", 12, 0.004)]
    assert mix_note(mix, pure=False) == "\n（下注 6：62% / 过牌：38%，按比例抽中）"
    assert mix_note([("call", None, 0.9), ("fold", None, 0.1)], pure=True).endswith("最大概率直接选）")
    assert mix_note(None, pure=False) == ""


def test_pot_button_names_pokernow_bet_buttons():
    from apai.live.session import pot_button

    assert pot_button(10, 20) == "1/2 池"
    assert pot_button(15, 20) == "3/4 池"
    assert pot_button(21, 20) == "满池"  # a chip of slack
    assert pot_button(7, 20) is None  # 1/3 pot has no button
    assert pot_button(5, 0) is None


def test_pokernow_tree_uses_only_button_sizes():
    from apai.solvers.postflop import TREES

    flop, later = TREES["pokernow"]
    for shape in (flop, later):
        for st in shape.sizes:
            assert set(st.bet) <= {50, 75, 100} and set(st.raise_) <= {100}


def test_multi_tree_has_three_bet_sizes_and_no_allin():
    from apai.solvers.postflop import TREES

    flop, later = TREES["multi"]
    assert flop.sizes[0].bet == [33, 75, 125] and not flop.add_allin
    assert all(st.bet == [33, 75, 125] and st.raise_ == [100] for st in later.sizes)
    assert not later.add_allin


def test_multi_allin_tree_adds_allin_on_turn_and_river_only():
    from apai.solvers.postflop import TREES

    flop, later = TREES["multi_allin"]
    assert flop is TREES["multi"][0]
    assert later.add_allin and all(st.bet == [33, 75, 125] for st in later.sizes)

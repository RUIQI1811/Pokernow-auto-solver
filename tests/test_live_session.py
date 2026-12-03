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

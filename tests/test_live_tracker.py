from apai.core.types import ActionKind, Street
from apai.live.snapshot import SeatSnapshot, TableSnapshot
from apai.live.tracker import HandTracker

# heads-up, chairs 3 (button, us) and 7, blinds 1/2, 200 chips each
ME, VIL = 3, 7


def snap(me_stack, me_bet, v_stack, v_bet, to_act, board=(), v_fold=False, hand=1):
    return TableSnapshot(
        seats=(
            SeatSnapshot(ME, "bot", me_stack, me_bet),
            SeatSnapshot(VIL, "friend", v_stack, v_bet, folded=v_fold),
        ),
        my_seat=ME,
        hole_cards=("As", "Kd"),
        board=tuple(board),
        button=ME,
        small_blind=1,
        big_blind=2,
        to_act=to_act,
        hand_number=hand,
    )


def kinds(t):
    return [(a.street, t.hand.chairs[a.seat], a.kind, a.to_amount) for a in t.hand.actions]


def test_full_hand():
    t = HandTracker()
    t.update(snap(199, 1, 198, 2, ME))
    obs = t.observation(snap(199, 1, 198, 2, ME))
    assert obs.seat == 0 and obs.button == 0 and obs.pot == 3
    assert obs.legal.call_amount == 1 and obs.legal.min_raise_to == 4 and obs.legal.max_raise_to == 200
    t.update(snap(194, 6, 198, 2, VIL))  # we raise to 6
    t.update(snap(194, 6, 194, 6, None))  # BB calls
    flop = ("Ah", "7c", "2d")
    t.update(snap(194, 0, 194, 0, VIL, flop))  # flop dealt, BB to act
    t.update(snap(194, 0, 194, 0, ME, flop))  # BB checks
    obs = t.observation(snap(194, 0, 194, 0, ME, flop))
    assert obs.street is Street.FLOP and obs.pot == 12 and obs.legal.can_check
    assert obs.legal.min_raise_to == 2
    t.update(snap(190, 4, 194, 0, VIL, flop))  # we bet 4
    t.update(snap(190, 4, 182, 12, ME, flop))  # BB raises to 12
    t.update(snap(182, 12, 182, 12, None, flop))  # we call
    turn = flop + ("9s",)
    t.update(snap(182, 0, 182, 0, VIL, turn))
    t.update(snap(182, 0, 182, 0, ME, turn))  # check
    t.update(snap(182, 0, 182, 0, VIL, turn))  # we check: the turn passes back to the BB
    assert kinds(t) == [
        (Street.PREFLOP, ME, ActionKind.POST_SB, 1),
        (Street.PREFLOP, VIL, ActionKind.POST_BB, 2),
        (Street.PREFLOP, ME, ActionKind.RAISE, 6),
        (Street.PREFLOP, VIL, ActionKind.CALL, 6),
        (Street.FLOP, VIL, ActionKind.CHECK, 0),
        (Street.FLOP, ME, ActionKind.BET, 4),
        (Street.FLOP, VIL, ActionKind.RAISE, 12),
        (Street.FLOP, ME, ActionKind.CALL, 12),
        (Street.TURN, VIL, ActionKind.CHECK, 0),
        (Street.TURN, ME, ActionKind.CHECK, 0),
    ]


def test_bb_option_check_closes_preflop():
    t = HandTracker()
    t.update(snap(199, 1, 198, 2, ME))
    t.update(snap(198, 2, 198, 2, VIL))  # we limp
    t.update(snap(198, 0, 198, 0, VIL, ("2c", "3c", "4c")))  # BB checked, flop dealt
    assert [a.kind for a in t.hand.actions][-2:] == [ActionKind.CALL, ActionKind.CHECK]
    assert t.hand.street is Street.FLOP and t.hand.collected == 4


def test_fold_and_new_hand():
    t = HandTracker()
    t.update(snap(199, 1, 198, 2, ME))
    t.update(snap(194, 6, 198, 2, VIL))
    t.update(snap(194, 6, 198, 2, None, v_fold=True))
    assert t.hand.actions[-1].kind is ActionKind.FOLD
    first = t.hand.hand_id
    t.update(snap(201, 2, 196, 1, VIL, hand=2))  # villain's button next hand... blinds from our view
    assert t.hand.hand_id != first and len(t.hand.actions) == 2

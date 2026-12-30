"""Player tendencies split by preflop role: preflop, then postflop as the preflop aggressor,
as a preflop caller, or in a limped pot.

Every voluntary action becomes a :class:`RoleAction`:

* preflop, by situation: ``open`` (nobody in yet), ``vs_limp`` (limpers in, chips to call),
  ``bb_option`` (big blind after limps), ``vs_open`` (one raise), ``vs_3bet`` (two or more);
* postflop, by role, fixed for the whole hand: ``aggressor`` is the last preflop raiser,
  ``caller`` anyone who called a preflop raise, ``limped`` when nobody raised preflop. With
  postflop active (bet / raise) or passive (check / call / fold) that gives the four cases:
  preflop aggressor active or passive postflop, preflop caller active or passive postflop;
* postflop, by situation: ``no_bet`` (the aggressor's chance to bet, or anyone's in a limped
  pot), ``donk`` (caller betting before the preflop aggressor acts on this street), ``probe``
  (caller betting after the preflop aggressor checked this street), ``facing_bet``,
  ``facing_raise``.

Labels are fold / passive (check or call) / aggressive (bet or raise), and aggressive actions
carry their size as a share of the pot before them. Only public actions and amounts are used.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from apai.core.types import ActionKind, HandHistory, Street
from apai.features.decisions import AGGRESSIVE, FOLD, PASSIVE, decision_points

_POSTS = (ActionKind.POST_SB, ActionKind.POST_BB)


@dataclass(frozen=True)
class RoleAction:
    player: str
    street: str
    role: str  # "preflop", "aggressor", "caller", "limped"
    situation: str
    label: int
    size: float | None = None  # aggressive only: chips added / pot before the action
    facing: float | None = None  # facing_bet / facing_raise: size of the bet or raise faced


# Sizes of the bet faced, as PokerNow's buttons: 1/2 pot, 3/4 pot, pot, and anything bigger
# (overbets and all-ins). Upper edges are the midpoints between buttons.
SIZE_BUCKETS = (("50", 0.625), ("75", 0.875), ("100", 1.5))


def size_bucket(frac: float) -> str:
    """Bucket of a bet of ``frac`` times the pot: "50", "75", "100" or "allin" (>= 1.5 pot)."""
    for name, edge in SIZE_BUCKETS:
        if frac < edge:
            return name
    return "allin"


def sized(situation: str, facing: float | None) -> str:
    """``situation`` with the faced size appended (``facing_bet@75``) where there is one."""
    return f"{situation}@{size_bucket(facing)}" if facing is not None else situation


def base_situation(situation: str) -> str:
    return situation.split("@", 1)[0]


def role_actions(hist: HandHistory) -> list[RoleAction]:
    out: list[RoleAction] = []
    pot = 0
    street = None
    street_bet: dict[int, int] = {}
    raises = 0
    last_size: float | None = None  # size of the last bet / raise on this street
    limpers: set[int] = set()
    initiative: int | None = None  # last preflop raiser, fixed for the rest of the hand
    last_aggr: int | None = None
    acted: set[int] = set()
    for a in hist.actions:
        if a.street is not street:
            if street is Street.PREFLOP:
                initiative = last_aggr
            street, street_bet, raises, acted, last_size = a.street, {}, 0, set(), None
        if a.kind in _POSTS:
            pot += a.amount
            street_bet[a.seat] = street_bet.get(a.seat, 0) + a.amount
            continue
        top = max(street_bet.values(), default=0)
        to_call = top - street_bet.get(a.seat, 0)
        label = (
            FOLD
            if a.kind is ActionKind.FOLD
            else AGGRESSIVE
            if a.kind in (ActionKind.BET, ActionKind.RAISE)
            else PASSIVE
        )
        if street is Street.PREFLOP:
            role = "preflop"
            if raises == 0 and to_call == 0:
                situation = "bb_option"  # big blind after limps: check or raise, no fold
            elif raises == 0:
                situation = "vs_limp" if limpers - {a.seat} else "open"
            else:
                situation = "vs_open" if raises == 1 else "vs_3bet"
        else:
            role = "limped" if initiative is None else "aggressor" if a.seat == initiative else "caller"
            if raises:
                situation = "facing_bet" if raises == 1 else "facing_raise"
            elif role == "caller":
                situation = "probe" if initiative in acted else "donk"
            else:
                situation = "no_bet"
        size = (a.amount - to_call) / max(pot + to_call, 1) if label == AGGRESSIVE else None
        facing = last_size if (street is not Street.PREFLOP and raises) else None
        out.append(RoleAction(hist.players[a.seat], street.value, role, situation, label, size, facing))
        if street is Street.PREFLOP and raises == 0 and a.kind is ActionKind.CALL:
            limpers.add(a.seat)
        pot += a.amount
        street_bet[a.seat] = street_bet.get(a.seat, 0) + a.amount
        acted.add(a.seat)
        if label == AGGRESSIVE:
            raises += 1
            last_aggr = a.seat
            last_size = size
    return out


def role_decision_points(hist: HandHistory) -> list[tuple[str, tuple, int]]:
    """Like :func:`decision_points`, with the role and situation in the context.

    Context: (street, position, "role/situation", size bucket, role). The size bucket stays at
    index 3, so :func:`apai.modeling.actions.legal_mask` reads it the same way.
    """
    out = []
    for (who, ctx, lab), r in zip(decision_points(hist), role_actions(hist), strict=True):
        out.append((who, (ctx[0], ctx[1], f"{r.role}/{r.situation}", ctx[3], r.role), lab))
    return out


@dataclass
class RoleCounts:
    """fold / passive / aggressive counts and aggressive sizes for one (street, role, situation)."""

    counts: list[int] = field(default_factory=lambda: [0, 0, 0])
    sizes: list[float] = field(default_factory=list)

    @property
    def n(self) -> int:
        return sum(self.counts)


def role_table(hands, by_size: bool = False) -> dict[str, dict[tuple[str, str, str], RoleCounts]]:
    """Per player: (street, role, situation) -> counts, over public views of ``hands``.

    ``by_size``: postflop situations facing a bet are split by the size faced
    (:func:`sized`, e.g. ``facing_bet@75``)."""
    out: dict[str, dict[tuple[str, str, str], RoleCounts]] = defaultdict(lambda: defaultdict(RoleCounts))
    for h in hands:
        for r in role_actions(h.public_view()):
            sit = sized(r.situation, r.facing) if by_size else r.situation
            c = out[r.player][(r.street, r.role, sit)]
            c.counts[r.label] += 1
            if r.size is not None:
                c.sizes.append(r.size)
    return out

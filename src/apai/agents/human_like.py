"""The ``_v3`` bots: heads-up opponents fitted to how people really played.

Each bot has a fixed style and does not adapt. In every situation (street, role, facing nothing, a
bet or a raise, size of the bet faced) it compares its hand strength with thresholds that were
fitted until it folds, calls and raises as often as a group of people did there
(``scripts/fit_human_bots.py``; numbers in ``human_v3.json``, sums over anonymized hands).
Bet sizes are drawn from the sizes those people used. Bluffs and slow plays are random, as often
as the hands shown at showdown suggest. Fitted with two players and about 100 big blinds.
"""

from __future__ import annotations

import json
import random
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from apai.agents.hand_strength import equity, preflop_percentile
from apai.core.types import Action, ActionKind, ActionRecord, HandHistory, Observation, Street
from apai.features.roles import RoleAction, role_actions
from apai.modeling.human_style import JAM, SIZE_EDGES, SPR_EDGES, size_kind, spot

STYLES_FILE = Path(__file__).with_name("human_v3.json")
SAMPLES = 100  # few on purpose: people misjudge their hands too
# People bet their middling hands small and their best ones big, mostly on the river
# (shown hands: 41% strong at under 0.4 pot, 67% at about pot). Lower = size and strength go closer together.
SIZE_BLUR = {"turn": 0.5, "river": 0.2}
PREFLOP_BLUR = 0.06  # preflop hands are misjudged by about this share of all hands


@lru_cache(maxsize=1)
def human_styles() -> dict[str, dict]:
    """Fitted parameters by bot name (``tag_v3``)."""
    if not STYLES_FILE.exists():
        return {}
    return json.loads(STYLES_FILE.read_text(encoding="utf-8"))


def cell_key(r: RoleAction, jam: bool) -> str:
    """The situation a threshold belongs to: :func:`spot`, plus the size class of the bet faced."""
    key = spot(r.street, r.role, r.situation, jam)
    return key if r.facing is None else f"{key}|{bisect_right(SIZE_EDGES, r.facing)}"


class HumanAgent:
    def __init__(self, style: str | dict, name: str | None = None, seed: int = 0) -> None:
        self.params = human_styles()[style] if isinstance(style, str) else style
        self.name = name or (style if isinstance(style, str) else "human")
        self.rng = random.Random(seed)
        self.bet_sizes: list[float] | None = None  # when set, first bets draw their pot fraction here
        self.log: list[tuple[str, float]] | None = None  # (cell, strength) of every decision, for fitting

    def act(self, obs: Observation) -> Action:
        if len(obs.players) != 2:
            raise ValueError("the _v3 bots only know heads-up play")
        r, jam = self._situation(obs)
        key = cell_key(r, jam)
        if obs.street is Street.PREFLOP:
            strength = 1 - preflop_percentile(*obs.hole_cards) + self.rng.gauss(0, PREFLOP_BLUR)
            bluff = slow = 0.0
        else:
            strength = equity(obs.hole_cards, obs.board, 1, SAMPLES, self.rng)
            strength += self.rng.random() / SAMPLES  # no ties, so a threshold can cut anywhere
            kind = "raise" if r.facing is not None else "bet"
            bluff = self.params["bluff"].get(key, 0.0)
            slow = self.params["slow"][f"{obs.street}|{kind}"]
        if self.log is not None:
            self.log.append((key, strength))
        keep, press = self.params["cells"].get(key, (0.5, 0.95))
        if strength >= press:
            if self.rng.random() >= slow:
                rank = (strength - press) / max(1.01 - press, 0.01)  # among the hands bet for value
                return self._press(obs, r, rank)
        elif self.rng.random() < bluff and (strength < keep or r.facing is None):
            return self._press(obs, r)
        if obs.legal.can_check:
            return Action.check()
        return Action.call() if strength >= keep else Action.fold()

    def _situation(self, obs: Observation) -> tuple[RoleAction, bool]:
        """What the pending decision is, told by the same code that sorts finished hands."""
        me = ActionRecord(obs.street, obs.seat, ActionKind.CHECK, 0, obs.me.street_bet)
        hist = HandHistory(
            hand_id="",
            table_id="",
            deck_seed=None,
            players=[p.name for p in obs.players],
            button=obs.button,
            small_blind=obs.small_blind,
            big_blind=obs.big_blind,
            starting_stacks=[],
            hole_cards={},
            board=list(obs.board),
            actions=[*obs.actions, me],
        )
        paid = [0, 0]
        for a in obs.actions:
            paid[a.seat] += a.amount
        eff = min(p.stack + x for p, x in zip(obs.players, paid, strict=True))
        return role_actions(hist)[-1], obs.street is Street.PREFLOP and max(paid) >= JAM * eff

    def _press(self, obs: Observation, r: RoleAction, rank: float | None = None) -> Action:
        """Bet or raise by a size people used here. ``rank`` (0 to 1): how good the hand is among those bet
        for value, None for a bluff."""
        legal = obs.legal
        if legal.min_raise_to is None:
            return Action.call()
        kind = size_kind(r.street, r.situation)
        top = max(p.street_bet for p in obs.players)
        after_call = obs.pot + legal.call_amount
        behind = min(p.stack + p.street_bet for p in obs.players) - obs.me.street_bet
        jam = self.params["jams"][kind][bisect_right(SPR_EDGES, behind / max(obs.pot, 1))]
        if self.bet_sizes and r.facing is None and r.street != "preflop":
            size = self.rng.choice(self.bet_sizes)
        elif self.rng.random() < jam:
            size = float("inf")
        else:
            sizes = self.params["sizes"][kind]  # small to big
            size = self.rng.choice(sizes)
            if rank is not None and r.street in SIZE_BLUR and r.facing is None:
                place = rank + self.rng.gauss(0, SIZE_BLUR[r.street])
                size = sizes[min(max(int(place * len(sizes)), 0), len(sizes) - 1)]
        most = min(legal.max_raise_to, max(legal.min_raise_to, obs.me.street_bet + behind))
        to = most if size * after_call >= most - top else round(top + size * after_call)
        if to >= 0.9 * most:  # nobody leaves a few chips behind
            to = most
        to = max(legal.min_raise_to, min(to, most))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)

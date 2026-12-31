"""The ``_v3`` bots: opponents fitted to how people really played.

Each bot has a fixed style and does not adapt. In every situation (street, role, facing nothing, a
bet or a raise, size of the bet faced) it compares its hand strength with thresholds that were
fitted until it folds, calls and raises as often as a group of people did there
(``scripts/fit_human_bots.py``; numbers in ``human_v3.json``, sums over anonymized hands).
Bet sizes are drawn from the sizes those people used. Bluffs and slow plays are random, as often
as the hands shown at showdown suggest. Fitted with about 100 big blinds, once heads-up and once
at a six-player table (``ring``, used whenever more than two players are dealt in); the bots of single
players only know heads-up play.
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

from apai.agents.hand_strength import equity, preflop_percentile
from apai.core.types import Action, ActionKind, ActionRecord, HandHistory, Observation, Street
from apai.modeling.human_style import Decision, decisions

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


def styles_id() -> str:
    """Changes when the bots' numbers do: matches against other numbers do not pair up."""
    return hashlib.sha256(json.dumps(human_styles(), sort_keys=True).encode()).hexdigest()[:12]


def cell_key(d: Decision) -> str:
    """The situation a threshold belongs to: the spot, plus the size class of the bet faced."""
    return d.spot if d.facing is None else f"{d.spot}|{d.facing}"


class HumanAgent:
    def __init__(self, style: str | dict, name: str | None = None, seed: int = 0) -> None:
        self.params = human_styles()[style] if isinstance(style, str) else style
        self.name = name or (style if isinstance(style, str) else "human")
        self.rng = random.Random(seed)
        self.bet_sizes: list[float] | None = None  # when set, first bets draw their pot fraction here
        self.log: list[tuple[str, float]] | None = None  # (cell, strength) of every decision, for fitting

    def act(self, obs: Observation) -> Action:
        params = self.params_for(len(obs.players))
        d = self.situation(obs)
        key = cell_key(d)
        faced = d.facing is not None
        if obs.street is Street.PREFLOP:
            strength = 1 - preflop_percentile(*obs.hole_cards) + self.rng.gauss(0, PREFLOP_BLUR)
            bluff = slow = 0.0
        else:
            strength = equity(obs.hole_cards, obs.board, 1, SAMPLES, self.rng)
            strength += self.rng.random() / SAMPLES  # no ties, so a threshold can cut anywhere
            bluff = params["bluff"].get(key, 0.0)
            slow = params["slow"][d.size_kind]
        if self.log is not None:
            self.log.append((key, strength))
        keep, press = params["cells"].get(key) or self.like(params["cells"], d)
        if strength >= press:
            if self.rng.random() >= slow:
                rank = (strength - press) / max(1.01 - press, 0.01)  # among the hands bet for value
                return self._press(obs, d, params, rank)
        elif self.rng.random() < bluff and (strength < keep or not faced):
            return self._press(obs, d, params)
        if obs.legal.can_check:
            return Action.check()
        return Action.call() if strength >= keep else Action.fold()

    def params_for(self, n_players: int) -> dict:
        """Heads-up numbers for two players, six-player numbers for more."""
        if n_players == 2:
            return self.params
        if "ring" not in self.params:
            raise ValueError(f"{self.name} only knows heads-up play")
        return self.params["ring"]

    @staticmethod
    def like(cells: dict[str, list[float]], d: Decision) -> tuple[float, float]:
        """Thresholds of a situation never met in the fit: the average over the same one in other
        positions, roles and sizes."""
        same = [v for k, v in cells.items() if k.split("|")[::2][:2] == [d.street, d.situation]]
        if not same:
            return 0.8, 0.97
        return sum(v[0] for v in same) / len(same), sum(v[1] for v in same) / len(same)

    def situation(self, obs: Observation) -> Decision:
        """What the pending decision is, told by the same code that sorts finished hands."""
        me = ActionRecord(obs.street, obs.seat, ActionKind.CHECK, 0, obs.me.street_bet)
        paid = [0] * len(obs.players)
        for a in obs.actions:
            paid[a.seat] += a.amount
        hist = HandHistory(
            hand_id="",
            table_id="",
            deck_seed=None,
            players=[p.name for p in obs.players],
            button=obs.button,
            small_blind=obs.small_blind,
            big_blind=obs.big_blind,
            starting_stacks=[p.stack + x for p, x in zip(obs.players, paid, strict=True)],
            hole_cards={},
            board=list(obs.board),
            actions=[*obs.actions, me],
        )
        return decisions(hist)[-1]

    def _press(self, obs: Observation, d: Decision, params: dict, rank: float | None = None) -> Action:
        """Bet or raise by a size people used here. ``rank`` (0 to 1): how good the hand is among those bet
        for value, None for a bluff."""
        if obs.legal.min_raise_to is None:
            return Action.call()
        first = d.facing is None and d.street != "preflop"
        if self.bet_sizes and first:
            size = self.rng.choice(self.bet_sizes)
        elif self.rng.random() < params["jams"][d.size_kind][d.spr]:
            size = float("inf")
        else:
            sizes = params["sizes"][d.size_kind]  # small to big
            size = self.rng.choice(sizes)
            street = d.street.rstrip("+")
            if rank is not None and street in SIZE_BLUR and first:
                place = rank + self.rng.gauss(0, SIZE_BLUR[street])
                size = sizes[min(max(int(place * len(sizes)), 0), len(sizes) - 1)]
        return self.sized(obs, size)

    @staticmethod
    def sized(obs: Observation, size: float) -> Action:
        """Bet or raise by ``size`` times the pot (after calling), kept within the rules."""
        legal = obs.legal
        top = max(p.street_bet for p in obs.players)
        after_call = obs.pot + legal.call_amount
        theirs = max(p.stack + p.street_bet for p in obs.active_opponents)
        behind = min(obs.me.stack + obs.me.street_bet, theirs) - obs.me.street_bet
        most = min(legal.max_raise_to, max(legal.min_raise_to, obs.me.street_bet + behind))
        to = most if size * after_call >= most - top else round(top + size * after_call)
        if to >= 0.9 * most:  # nobody leaves a few chips behind
            to = most
        to = max(legal.min_raise_to, min(to, most))
        return Action(ActionKind.RAISE if legal.facing_bet else ActionKind.BET, to)

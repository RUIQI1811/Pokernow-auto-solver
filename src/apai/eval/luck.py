"""Score finished heads-up hands against a ``_v3``, ``odd`` or ``shift`` bot with most of the luck taken out.

The bot's chances are known for every hand it could hold (:func:`action_chances`), so
:func:`score` replaces its one hand by all hands it could hold, weighted by how likely it would
have played them this way, and subtracts what the dealt cards and the bot's random choices gave us
over their average (AIVAT, Burch et al. 2018; docs/phase12-low-variance-compare.md). The subtracted
terms are zero on average, so the mean stays what it was. For scoring after a match only: it reads
the bot's program, which no agent may do.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from apai.agents.hand_strength import preflop_percentile
from apai.agents.human_like import PREFLOP_BLUR, SAMPLES, SIZE_BLUR, HumanAgent, cell_key
from apai.agents.odd import OddAgent
from apai.agents.trained_gto import line_of
from apai.core.types import Action, ActionKind, HandHistory, Observation, Street
from apai.env.table import Table, TableConfig
from apai.eval.card_tables import CARD_INDEX, CARDS, COMBOS, HAS_CARD, FlopTables, combo, preflop_vs_each

PASSIVE, FOLD = "passive", "fold"  # check or call; a bet or raise is keyed by its amount ("to")
_STEPS = np.arange(2 * SAMPLES + 1) / (2 * SAMPLES)  # equities the bot can measure (ties are halves)
_POINTS = 8  # per step, for the random tie breaker added to the equity


class ImpossibleAction(ValueError):
    """The bot did something that its program never does with the hand it held."""


@lru_cache(maxsize=1)
def _preflop_strength() -> np.ndarray:
    return np.array([1 - preflop_percentile(CARDS[a], CARDS[b]) for a, b in COMBOS])


def measured(win: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """(hands, 201) chances of each equity the bot measures with SAMPLES random runouts."""
    size = 2 * SAMPLES + 1
    z = np.exp(-2j * np.pi * np.arange(size) / size)[None, :]
    one = (1 - win - tie)[:, None] + tie[:, None] * z + win[:, None] * z * z
    return np.maximum(np.fft.ifft(one**SAMPLES, axis=1).real, 0)


def odd_chances(bot: OddAgent, obs: Observation) -> dict[str | int, np.ndarray]:
    """:func:`action_chances` of a bot with odd habits. Mirrors :meth:`OddAgent.act`."""
    state = line_of(obs)[0]
    out: dict[str | int, np.ndarray] = {}
    for k, p in enumerate(bot.habits.chances(state, np.arange(len(COMBOS))).T):
        if p.any():
            act = bot.action(obs, state, k)
            kinds = {ActionKind.FOLD: FOLD, ActionKind.CHECK: PASSIVE, ActionKind.CALL: PASSIVE}
            key = kinds.get(act.kind, act.amount)
            out[key] = out.get(key, 0) + p
    return out


def action_chances(
    bot: HumanAgent | OddAgent, obs: Observation, seen: np.ndarray | None
) -> dict[str | int, np.ndarray]:
    """Chance of every action of ``bot`` for each of the 1326 hands it could hold.

    ``seen``: :func:`measured` equities on this board, None before the flop. The hole cards in
    ``obs`` are not used. Mirrors :meth:`HumanAgent.act`."""
    if isinstance(bot, OddAgent):
        return odd_chances(bot, obs)
    if bot.bet_sizes:
        raise ValueError("set bet sizes are not supported")
    params = bot.params_for(len(obs.players))
    d = bot.situation(obs)
    key = cell_key(d)
    faced = d.facing is not None
    keep, press = params["cells"].get(key) or bot.like(params["cells"], d)
    if seen is None:
        bluff = slow = 0.0

        def at_least(x: float) -> np.ndarray:
            return ndtr((_preflop_strength() - x) / PREFLOP_BLUR)
    else:
        bluff = min(params["bluff"].get(key, 0.0), 1.0)  # a fitted number above 1 means always
        slow = params["slow"][d.size_kind]

        def at_least(x: float) -> np.ndarray:
            return seen @ np.clip((_STEPS + 1 / SAMPLES - x) * SAMPLES, 0, 1)

    strong, fine = at_least(press), at_least(keep)
    middle = np.maximum(fine - strong, 0)  # good enough to stay, not to bet
    weak = 1 - np.maximum(fine, strong)
    odd = np.maximum(strong - fine, 0)  # thresholds in the wrong order: bets or folds
    value = strong * (1 - slow)
    bluffs = bluff * (weak + (0 if faced else middle))
    stay = slow * (strong - odd) + middle * (1 if faced else 1 - bluff)
    leave = slow * odd + weak * (1 - bluff)
    out: dict[str | int, np.ndarray] = {}
    if obs.legal.can_check:
        out[PASSIVE] = stay + leave
    else:
        out[PASSIVE], out[FOLD] = stay, leave
    if obs.legal.min_raise_to is None:
        out[PASSIVE] = out[PASSIVE] + value + bluffs
        return out
    jam = params["jams"][d.size_kind][d.spr]
    sizes = params["sizes"][d.size_kind]
    street = d.street.rstrip("+")
    even = np.full(len(sizes), 1 / len(sizes))
    by_size = (value + bluffs)[:, None] * even[None, :]
    if street in SIZE_BLUR and not faced and seen is not None:
        by_size = bluffs[:, None] * even[None, :]
        by_size += (1 - slow) * (seen @ _size_by_strength(press, len(sizes), SIZE_BLUR[street]))
    to = bot.sized(obs, float("inf")).amount
    out[to] = jam * (value + bluffs)
    for k, size in enumerate(sizes):
        to = bot.sized(obs, size).amount
        out[to] = out.get(to, 0) + (1 - jam) * by_size[:, k]
    return out


@lru_cache(maxsize=4096)
def _size_by_strength(press: float, n: int, blur: float) -> np.ndarray:
    """(201, n) chance that a hand of this measured equity is bet for value at the k-th size."""
    low = np.clip((press - _STEPS) * SAMPLES, 0, 1)[:, None]  # below this the tie breaker is too small
    at = low + (1 - low) * (np.arange(_POINTS) + 0.5) / _POINTS
    rank = (_STEPS[:, None] + at / SAMPLES - press) / max(1.01 - press, 0.01)
    edges = np.arange(1, n) / n
    below = ndtr((edges[None, None, :] - rank[:, :, None]) / blur)
    cdf = np.concatenate([np.zeros((*rank.shape, 1)), below, np.ones((*rank.shape, 1))], axis=2)
    return np.diff(cdf, axis=2).mean(axis=1) * (1 - low)


class _Replay:
    """Plays the recorded actions of one seat and keeps what that seat saw."""

    def __init__(self, name: str, todo: list, views: list) -> None:
        self.name, self.todo, self.views = name, todo, views

    def act(self, obs: Observation) -> Action:
        self.views.append(obs)
        kind, to = self.todo[len(self.views) - 1]
        return Action(kind, to if kind in (ActionKind.BET, ActionKind.RAISE) else None)


def stacked_deck(hole_cards: dict[int, Sequence[str]], button: int, board: Sequence[str]) -> list[str]:
    """A deck, top first, that deals these cards heads-up; board cards not given are any others."""
    first, second = hole_cards[(button + 1) % 2], hole_cards[button]
    used = {*first, *second, *board}
    spare = [c for c in CARDS if c not in used]
    full = [*board, *spare[: 5 - len(board)]]
    burn = spare[5:8]
    dealt = [first[0], second[0], first[1], second[1]]
    dealt += [burn[0], *full[:3], burn[1], full[3], burn[2], full[4]]
    return dealt + [c for c in CARDS if c not in dealt]


def replay(record: dict, stack: int = 200) -> tuple[HandHistory, list[Observation]]:
    """The hand of a ``--save-hands`` line, and what the player to act saw at each decision."""
    names, button = record["players"], record["button"]
    deck = stacked_deck({int(s): c for s, c in record["hole_cards"].items()}, button, record["board"])
    todo = [(ActionKind(a[2]), a[4]) for a in record["actions"] if not a[2].startswith("post_")]
    views: list[Observation] = []
    table = Table(TableConfig(n_players=2, starting_stack=stack))
    hist = table.play_hand([_Replay(n, todo, views) for n in names], button=button, deck=deck)
    if hist.payoffs != record["payoffs"] or len(views) != len(todo):
        raise ValueError(f"hand {record['index']} does not replay as recorded")
    return hist, views


@dataclass(frozen=True)
class Score:
    """Chips won by the agent in one hand: ``won`` as played, ``fair`` without the luck. ``fair`` is
    ``shown`` (the result averaged over the hands the bot could hold) minus ``cards`` and ``choices``."""

    won: float
    shown: float
    cards: float
    choices: float
    # per decision of the bot, in order: its [fold, passive, aggressive] chances, averaged over the hands
    # it could hold at that point
    bot_shares: tuple[tuple[float, float, float], ...] = ()

    @property
    def fair(self) -> float:
        return self.shown - self.cards - self.choices


class DeckScorer:
    """Scores hands dealt from one deck; keeps the tables they share."""

    def __init__(self) -> None:
        self._flops: dict[tuple, FlopTables] = {}
        self._seen: dict[tuple, np.ndarray] = {}
        self._mine: dict[tuple, np.ndarray] = {}

    def _tables(self, board: tuple[str, ...]) -> FlopTables:
        if board[:3] not in self._flops:
            self._flops[board[:3]] = FlopTables(list(board[:3]))
        return self._flops[board[:3]]

    def _bot_sees(self, board: tuple[str, ...]) -> np.ndarray | None:
        if not board:
            return None
        if board not in self._seen:
            self._seen[board] = measured(*self._tables(board).vs_random(list(board[3:])))
        return self._seen[board]

    def _equity(self, mine: int, board: tuple[str, ...]) -> np.ndarray:
        """My equity against each hand the bot could hold."""
        if not board:
            return preflop_vs_each(mine)
        if (mine, board) not in self._mine:
            self._mine[mine, board] = self._tables(board).vs_each(mine, list(board[3:]))
        return self._mine[mine, board]

    def score(self, record: dict, bot: HumanAgent | OddAgent, agent: str = "gto", stack: int = 200) -> Score:
        if isinstance(bot, OddAgent):
            bot.new_hand(record["index"])
        hist, views = replay(record, stack)
        me = hist.players.index(agent)
        him = 1 - me
        mine, his = combo(hist.hole_cards[me]), combo(hist.hole_cards[him])
        paid = [0, 0]
        street_start = [0, 0]
        acts = [a for a in hist.actions if a.kind not in (ActionKind.POST_SB, ActionKind.POST_BB)]
        for a in hist.actions:
            if a not in acts:
                paid[a.seat] += a.amount
        weight = (~HAS_CARD[COMBOS[mine]].any(axis=0)).astype(float)
        equity = self._equity(mine, ())
        street, cards, choices = Street.PREFLOP, 0.0, 0.0
        shares: list[tuple[float, float, float]] = []

        def worth(w: np.ndarray, stake: float) -> float:
            """My result at a showdown for ``stake`` each, on average over his hands ``w``."""
            total = w.sum()
            return stake * (2 * float(w @ equity) / total - 1) if total > 0 else 0.0

        for a, obs in zip(acts, views, strict=True):
            if a.street is not street:
                before = worth(weight, paid[me])
                weight = weight * ~HAS_CARD[[CARD_INDEX[c] for c in obs.board]].any(axis=0)
                equity = self._equity(mine, obs.board)
                cards += worth(weight, paid[me]) - before
                street, street_start = a.street, list(paid)
            if a.seat == him:
                chances = action_chances(bot, obs, self._bot_sees(obs.board))
                after = {}
                for act, p in chances.items():
                    if act == FOLD:
                        after[act] = float(paid[him])
                    elif act == PASSIVE:
                        after[act] = worth(weight * p, paid[me])
                    else:  # I fold, or call
                        after[act] = max(-paid[me], worth(weight * p, street_start[him] + act))
                total = weight.sum()
                played = {act: float(weight @ p) / total for act, p in chances.items()}
                average = sum(p * after[act] for act, p in played.items())
                fold, passive = played.get(FOLD, 0.0), played[PASSIVE]
                shares.append((fold, passive, 1 - fold - passive))
                done = (
                    FOLD
                    if a.kind is ActionKind.FOLD
                    else a.to_amount
                    if a.kind in (ActionKind.BET, ActionKind.RAISE)
                    else PASSIVE
                )
                if done not in chances or chances[done][his] <= 0:
                    raise ImpossibleAction(f"hand {record['index']}: {a} with {hist.hole_cards[him]}")
                weight = weight * chances[done]
                choices += after[done] - average
            paid[a.seat] += a.amount
        last = acts[-1]
        if last.kind is ActionKind.FOLD:
            shown = float(-paid[me] if last.seat == me else paid[him])
        else:
            shown = worth(weight, min(paid))
        return Score(hist.payoffs[me], shown, cards, choices, tuple(shares))

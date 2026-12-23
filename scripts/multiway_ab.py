"""Cheap paired check of the multiway search against the rule it would replace.

  python scripts/multiway_ab.py --preflop ring4-100bb --bots station,passive,lag --seed 100 --minutes 25

Every hand is first played with the rule. Only hands in which the rule made a multiway
decision are played again with the search (same cards, same random numbers); all others are
identical in both arms. When two players see the flop the hand is finished by the equity
fallback instead of a solve: it is the same in both arms and never counted.
``--reads N`` adds a third arm, the search with a read on every opponent (live trust settings):
the reads come from N hands played with the rule beforehand and then stay as they are.
Writes one line per deck to <out>; --report only prints the summary of existing files.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from apai.agents import make_agent
from apai.agents.offset_gto import aggr_limits
from apai.agents.ring_gto import RingGtoAgent, RingOffsetGtoAgent
from apai.core.types import Street
from apai.env import TableConfig
from apai.env.table import Table
from apai.solvers.gtopen import GTOpenServer
from apai.solvers.preflop import LazyPreflop


class _SkipHeadsUp:
    def _see_flop(self, obs):
        super()._see_flop(obs)
        self._heads_up_flop = len(self._flop_seats) == 2

    def _postflop_action(self, obs):
        return None if self._heads_up_flop else super()._postflop_action(obs)


class _MultiwayOnly(_SkipHeadsUp, RingGtoAgent):
    pass


class _WithReads(_SkipHeadsUp, RingOffsetGtoAgent):
    pass


def report(files: list[Path]) -> None:
    """Differences between arms in bb per multiway hand; the error is over decks."""
    rows = [(f.stem, [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]) for f in files]
    rows.append(("all", [d for _, decks in rows for d in decks]))
    for name, decks in rows:
        hands = [h for d in decks for h in d["hands"]]
        if len(hands) < 2:
            continue
        print(f"{name}: {len(hands)} multiway hands")
        pairs = [("search", "rule")]
        if all("reads" in h for h in hands):
            pairs += [("reads", "rule"), ("reads", "search")]
        for x, y in pairs:
            diffs = [sum(h[x] - h[y] for h in d["hands"]) / 2 for d in decks]
            mean = sum(diffs) / len(diffs)
            sd = math.sqrt(sum((v - mean) ** 2 for v in diffs) * len(diffs) / (len(diffs) - 1))
            print(f"  {x} - {y}: {sum(diffs) / len(hands):+.2f} ± {1.96 * sd / len(hands):.2f} bb each")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflop", default="ring4-100bb")
    ap.add_argument("--bots", default="station,passive,lag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--reads", type=int, default=0, metavar="N", help="also search with reads from N hands")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("experiments/multiway_ab.jsonl"))
    ap.add_argument("--report", type=Path, nargs="+", help="only summarize these files")
    args = ap.parse_args()
    if args.report:
        report(args.report)
        return

    bots = args.bots.split(",")
    n = len(bots) + 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with GTOpenServer(threads=args.threads) as client, args.out.open("w", encoding="utf-8") as out:
        preflop = LazyPreflop.load(client, args.preflop)
        common = dict(name="hero", iterations={Street.TURN: 60, Street.RIVER: 100}, target_exploit_pct=1.0)
        rule = _MultiwayOnly(client, preflop, **common)
        search = _MultiwayOnly(
            client, preflop, multiway_search=True, multiway_iterations=args.iters, **common
        )
        arms = {"search": search}
        if args.reads:
            # the live settings of scripts/ring_vs_bots.py --hero offset
            arms["reads"] = _WithReads(
                client,
                preflop,
                multiway_search=True,
                multiway_iterations=args.iters,
                refresh=200,
                first_read=50,
                trust=0.3,
                trust_ramp=200,
                trust_max=0.6,
                trust_max_hands=1000,
                pf_reads=True,
                pf_reads_aggr=aggr_limits("0.65,0.75"),
                **common,
            )
        others = [make_agent(b, name=f"{b}{j}") for j, b in enumerate(bots)]
        table = Table(TableConfig(n_players=n, starting_stack=200))

        def play(hero, deck: int, rotation: int):
            seating = [None] * n
            for j, agent in enumerate([hero, *others]):
                seating[(j + rotation) % n] = agent
                agent.rng.seed(f"{args.seed}/{deck}/{rotation}/{agent.name}")
            hist = table.play_hand(seating, deck_seed=args.seed * 1_000_003 + deck, button=deck % n)
            return hist

        def won(hist) -> int:
            return hist.payoffs[hist.players.index("hero")]

        for k in range(args.reads):  # decks far from those of the comparison
            arms["reads"].observe(play(rule, 500_000 + k // n, k % n))
        start, deck = time.monotonic(), 0
        while time.monotonic() - start < 60 * args.minutes:
            hands = []
            for rotation in range(n):
                before = rule.stats["multiway_decisions"]
                chips = won(play(rule, deck, rotation))
                if rule.stats["multiway_decisions"] > before:
                    row = {"rotation": rotation, "rule": chips}
                    hands.append(row | {k: won(play(arm, deck, rotation)) for k, arm in arms.items()})
            out.write(json.dumps({"deck": deck, "hands": hands}) + "\n")
            out.flush()
            deck += 1
        for name, arm in arms.items():
            keep = ("mw_", "offset_", "fallback")
            print(name, {k: round(v, 1) for k, v in sorted(arm.stats.items()) if k.startswith(keep)})
    report([args.out])


if __name__ == "__main__":
    main()

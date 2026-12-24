"""Cheap paired check of the multiway search against the rule it would replace.

  python scripts/multiway_ab.py --preflop ring4-100bb --bots station,passive,lag --seed 100 --minutes 25

Every hand is first played with the rule. Only hands in which the rule made a multiway
decision are played again with the search (same cards, same random numbers); all others are
identical in both arms. When two players see the flop the hand is finished by the equity
fallback instead of a solve: it is the same in both arms and never counted.
``--reads N`` adds a third arm, the search with a read on every opponent (live trust settings):
the reads come from N hands played with the rule beforehand and then stay as they are.
``--no-plain`` leaves the search without reads out.
Writes one line per deck to <out>; --report only prints the summary of existing files.
``--hands N`` plays until N multiway hands instead of for --minutes, and ``--resume`` goes on
after the decks that are already in <out>. Agent counters are of the last start only, in <out>.stats.json.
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


def saved_decks(path: Path) -> list[dict]:
    """The decks in a result file; a line cut off by a crash is dropped from it."""
    if not path.exists():
        return []
    decks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            decks.append(json.loads(line))
        except ValueError:
            break
    path.write_text("".join(json.dumps(d) + "\n" for d in decks), encoding="utf-8")
    return decks


def report(files: list[Path]) -> None:
    """Differences between arms in bb per multiway hand; the error is over decks."""
    rows = [(f.stem, [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]) for f in files]
    rows.append(("all", [d for _, decks in rows for d in decks]))
    for name, decks in rows:
        hands = [h for d in decks for h in d["hands"]]
        if len(hands) < 2:
            continue
        print(f"{name}: {len(hands)} multiway hands")
        arms = [a for a in ("search", "reads") if all(a in h for h in hands)]
        pairs = [(a, "rule") for a in arms] + ([("reads", "search")] if len(arms) == 2 else [])
        for x, y in pairs:
            diffs = [sum(h[x] - h[y] for h in d["hands"]) / 2 for d in decks]
            mean = sum(diffs) / len(diffs)
            sd = math.sqrt(sum((v - mean) ** 2 for v in diffs) * len(diffs) / (len(diffs) - 1))
            dealt = sum(d.get("dealt", 0) for d in decks)
            per_100 = f", {100 * sum(diffs) / dealt:+.1f} bb/100 over all hands" if dealt else ""
            print(
                f"  {x} - {y}: {sum(diffs) / len(hands):+.2f} ± {1.96 * sd / len(hands):.2f} bb each{per_100}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflop", default="ring4-100bb")
    ap.add_argument("--bots", default="station,passive,lag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--reads", type=int, default=0, metavar="N", help="also search with reads from N hands")
    ap.add_argument("--no-plain", action="store_true", help="leave out the search without reads")
    ap.add_argument("--hands", type=int, default=0, help="stop at this many multiway hands, not by time")
    ap.add_argument("--turn-iters", type=int, default=60, help="solves once two players are left")
    ap.add_argument("--river-iters", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("experiments/multiway_ab.jsonl"))
    ap.add_argument("--report", type=Path, nargs="+", help="only summarize these files")
    args = ap.parse_args()
    if args.report:
        report(args.report)
        return

    if args.no_plain and not args.reads:
        ap.error("--no-plain needs --reads")
    bots = args.bots.split(",")
    n = len(bots) + 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = saved_decks(args.out) if args.resume else []
    found = sum(len(d["hands"]) for d in done)
    if args.hands and found >= args.hands:
        report([args.out])
        return
    mode = "a" if args.resume else "w"
    with GTOpenServer(threads=args.threads) as client, args.out.open(mode, encoding="utf-8") as out:
        preflop = LazyPreflop.load(client, args.preflop)
        later = {Street.TURN: args.turn_iters, Street.RIVER: args.river_iters}
        common = dict(name="hero", iterations=later, target_exploit_pct=1.0)
        rule = _MultiwayOnly(client, preflop, **common)
        arms = {}
        if not args.no_plain:
            arms["search"] = _MultiwayOnly(
                client, preflop, multiway_search=True, multiway_iterations=args.iters, **common
            )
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
        start, deck = time.monotonic(), len(done)
        while found < args.hands if args.hands else time.monotonic() - start < 60 * args.minutes:
            hands = []
            for rotation in range(n):
                before = rule.stats["multiway_decisions"]
                chips = won(play(rule, deck, rotation))
                if rule.stats["multiway_decisions"] > before:
                    row = {"rotation": rotation, "rule": chips}
                    hands.append(row | {k: won(play(arm, deck, rotation)) for k, arm in arms.items()})
            out.write(json.dumps({"deck": deck, "dealt": n, "hands": hands}) + "\n")
            out.flush()
            deck += 1
            found += len(hands)
        stats = {name: dict(arm.stats) for name, arm in arms.items()}
        args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        for name, arm in arms.items():
            keep = ("mw_", "offset_", "fallback")
            print(name, {k: round(v, 1) for k, v in sorted(arm.stats.items()) if k.startswith(keep)})
    report([args.out])


if __name__ == "__main__":
    main()

"""Try the live suggestions before a real table: the agent of live_server.py, with its settings, plays a bot.

Takes every flag of live_server.py. Not a measure of strength; it shows errors and how long a suggestion takes::

    python scripts/try_live.py --flop-library ../flop_library --reads try_reads.json --log try_live.log
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict

from live_server import live_agent, parser

from apai.agents import make_agent
from apai.env import TableConfig
from apai.eval import run_match
from apai.solvers.gtopen import GTOpenServer


class Timed:
    """The live agent at a simulated table: times every decision and learns from every finished hand."""

    name = "apai"

    def __init__(self, agent) -> None:
        self.agent = agent
        self.seconds: dict[str, list[float]] = defaultdict(list)
        self.learning: list[float] = []

    def act(self, obs):
        t = time.monotonic()
        action = self.agent.act(obs)
        self.seconds[obs.street.value].append(time.monotonic() - t)
        return action

    def observe(self, hist) -> None:
        t = time.monotonic()
        self.agent.observe(hist)
        self.learning.append(time.monotonic() - t)


def main() -> None:
    ap = parser()
    ap.add_argument("--bot", default="tag_v3")
    ap.add_argument("--plan", default="100:80,200:30,400:30,500:10", help="stack in big blinds:hands, ...")
    ap.add_argument("--seed", type=int, default=900)
    args = ap.parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(message)s")
    if args.reads.exists():
        raise SystemExit(f"{args.reads} exists: give --reads a new file, so that no real read is changed")
    with GTOpenServer() as client:
        agent = live_agent(client, args)
        bot = make_agent(args.bot, name=args.bot, seed=args.seed)
        for k, part in enumerate(args.plan.split(",")):
            depth, hands = map(int, part.split(":"))
            hero = Timed(agent)
            config = TableConfig(n_players=2, starting_stack=depth * 2)
            run_match([hero, bot], config, hands, seed=args.seed + k, duplicate=False, on_hand=hero.observe)
            print(f"{depth}bb, {hands} hands: {agent.status()}")
            for street, x in hero.seconds.items():
                print(
                    f"  {street:8s}{len(x):4d} decisions  mean {sum(x) / len(x):5.2f} s  slowest {max(x):5.2f} s"
                )
            print(f"  learning from a hand: slowest {max(hero.learning):.2f} s", flush=True)
        for kind, one in (("trained", agent.trained_agent), ("counted", agent.agent)):
            if one is not None:
                keep = ("decisions", "fallback", "solve_errors", "read_errors", "beyond_tree", "pure_picks")
                print(kind, {key: one.stats[key] for key in keep}, "reads used", one.stats["read_flop"])


if __name__ == "__main__":
    main()

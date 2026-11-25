"""Long-run invariant check: play many random hands and verify chips are conserved.

python scripts/soak.py --hands 100000 --players 6
"""

from __future__ import annotations

import argparse
import random
import time

from apai.agents import RandomAgent
from apai.env import Table, TableConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hands", type=int, default=100_000)
    p.add_argument("--players", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    stacks = [rng.randint(200, 1000) for _ in range(a.players)]
    table = Table(TableConfig(n_players=a.players, stack_mode="persistent", starting_stacks=stacks))
    agents = [RandomAgent(f"r{i}", seed=a.seed * 100 + i) for i in range(a.players)]
    start, errors, records = time.perf_counter(), 0, 0
    for k in range(a.hands):
        h = table.play_hand(agents, deck_seed=a.seed * 10_000_019 + k)
        records += len(h.actions)
        if sum(h.payoffs) != 0 or any(x.amount < 0 for x in h.actions):
            errors += 1
        if sum(table.stacks) != sum(h.starting_stacks):
            errors += 1
    dt = time.perf_counter() - start
    print(f"{a.hands} hands, {records} actions, {errors} errors, {dt:.0f}s ({a.hands / dt:.0f} hands/s)")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()

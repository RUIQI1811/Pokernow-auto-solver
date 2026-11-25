"""Command line: ``apai sim`` runs a duplicate match between baseline agents."""

from __future__ import annotations

import argparse
import json

from apai.agents import make_agent
from apai.env.table import TableConfig
from apai.eval.arena import run_match


def _sim(args: argparse.Namespace) -> None:
    specs = [s for s in args.agents.split(",") if s]
    if len(specs) != args.players:
        raise SystemExit(f"--agents needs {args.players} entries, got {len(specs)}")
    seen: dict[str, int] = {}
    agents = []
    for i, spec in enumerate(specs):
        seen[spec] = seen.get(spec, 0) + 1
        name = spec if specs.count(spec) == 1 else f"{spec}{seen[spec]}"
        agents.append(make_agent(spec, name=name, seed=args.seed * 100 + i))
    cfg = TableConfig(
        n_players=args.players,
        small_blind=args.sb,
        big_blind=args.bb,
        starting_stack=args.stack,
    )
    store = None
    if args.db:
        from apai.storage import HandStore

        store = HandStore(args.db)
    buffer = []

    def on_hand(h):
        buffer.append(h)
        if store and len(buffer) >= 500:
            store.add(buffer)
            buffer.clear()

    res = run_match(agents, cfg, args.decks, seed=args.seed, on_hand=on_hand if store else None)
    if store:
        store.add(buffer)
        store.close()
    if args.json:
        print(json.dumps({k: v.to_dict() for k, v in res.summaries.items()}, indent=2))
    else:
        print(res.table())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="apai")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim", help="duplicate match between baseline agents")
    s.add_argument("--players", type=int, default=6)
    s.add_argument("--agents", default="tag,lag,nit,station,maniac,passive")
    s.add_argument("--decks", type=int, default=200, help="each deck is played once per seat rotation")
    s.add_argument("--sb", type=int, default=1)
    s.add_argument("--bb", type=int, default=2)
    s.add_argument("--stack", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--db", help="DuckDB file to store hand histories")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_sim)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

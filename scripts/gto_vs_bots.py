"""Heads-up duplicate matches: baseline GTO agent vs each rule-based archetype.

Every deck is played twice with seats swapped, so card luck cancels. One
GTOpen server is started per run (or pass --gtopen-url). Results and the
agent's solve statistics go to experiments/<date>-gto-vs-bots/<tag>.json.

  python scripts/gto_vs_bots.py --decks 20 --flop-iters 20 --tag smoke

``--agent live`` plays what live_server.py plays at this stack, the usual control arm; flags given next to it
change it (``--agent live --trust 0.9``). From 200 decks on a run needs ``--plan`` (apai.eval.plans).

``--agent offset`` plays the offset GTO agent instead (Phase 5): GTO re-solved each street
against a read on the opponent taken only from the public histories of this match,
refreshed every ``--refresh`` hands. Same ``--seed`` = same decks, so the two arms pair up
deck by deck.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from contextlib import nullcontext
from pathlib import Path

from live_server import parser as live_parser

from apai.agents import make_agent
from apai.agents.gto_hu import HeadsUpGtoAgent
from apai.agents.human_like import styles_id
from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker, aggr_limits
from apai.agents.trained_gto import PlayerRead, TrainedGtoAgent
from apai.core.types import Street
from apai.env import TableConfig
from apai.eval import run_match
from apai.eval.metrics import summarize
from apai.eval.plans import V3, NoPlan, check_run
from apai.eval.river_replay import RiverAgent, RiverReplays, TurnKeeper
from apai.live.settings import match_settings
from apai.modeling.trained_read import TrainedRead
from apai.solvers.flop_library import FlopLibrary
from apai.solvers.gtopen import PINNED_COMMIT, GTOpenClient, GTOpenServer
from apai.solvers.postflop import TREES


def street_ints(spec: str) -> dict[Street, int]:
    """Parse "flop=20,turn=100" into {Street.FLOP: 20, Street.TURN: 100}."""
    out = {}
    for part in filter(None, spec.split(",")):
        k, v = part.split("=")
        out[Street(k.strip())] = int(v)
    return out


def hand_record(hist, index: int, stats: dict, before: dict) -> dict:
    """One hand for offline analysis: everything, including both players' cards (never fed
    back to an agent), and how the GTO agent's counters moved during the hand."""
    return {
        "index": index,  # play order; index // 2 is the deck
        "players": hist.players,
        "button": hist.button,
        "hole_cards": {str(k): list(v) for k, v in hist.hole_cards.items()},
        "board": hist.board,
        "actions": [
            [a.street.value, a.seat, a.kind.value, a.amount, a.to_amount, a.all_in] for a in hist.actions
        ],
        "shown": {str(k): list(v) for k, v in hist.shown.items()},
        "payoffs": hist.payoffs,
        "counters": {
            k: round(v - before.get(k, 0), 3)
            for k, v in stats.items()
            if isinstance(v, (int, float)) and v != before.get(k, 0)
        },
    }


def main() -> None:
    args = parse()
    play(args)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--plan", default=None, help="the match in apai.eval.plans.PLANS that this run belongs to"
    )
    ap.add_argument("--opponents", default=",".join(V3))
    ap.add_argument("--decks", type=int, default=20, help="decks per opponent; each is played twice")
    ap.add_argument("--stack", type=int, default=200, help="starting stack in chips (blinds 1/2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flop-iters", type=int, default=60)
    ap.add_argument("--turn-iters", type=int, default=200)
    ap.add_argument("--river-iters", type=int, default=300)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--gtopen-url", default=None)
    ap.add_argument(
        "--flop-library", type=Path, default=None, help="precomputed flops (build_flop_library.py)"
    )
    ap.add_argument("--tree", choices=sorted(TREES), default="default", help="bet sizes (postflop.TREES)")
    ap.add_argument(
        "--pure-above",
        type=float,
        default=None,
        help="play the top action for sure when the solve gives it at least this share",
    )
    ap.add_argument(
        "--exact-size",
        action="store_true",
        help="turn and river: solve again with the opponent's real bet size when the tree lacks it",
    )
    ap.add_argument(
        "--bot-bet-sizes",
        default="",
        help="the bot opens postflop betting with a random one of these pot fractions instead of "
        "its own size (e.g. 0.08,0.15,0.25,1.5,2)",
    )
    ap.add_argument("--agent", choices=["gto", "offset", "trained", "live"], default="gto")
    ap.add_argument("--trust", type=float, default=0.5, help="offset, trained: trust in the read (1 = full)")
    ap.add_argument("--refresh", type=int, default=200, help="offset: hands between read updates")
    ap.add_argument(
        "--first-read", type=int, default=None, help="offset: early reads every N hands until --refresh"
    )
    ap.add_argument(
        "--trust-ramp",
        type=int,
        default=None,
        help="offset, trained: a read from fewer hands than N gets trust * hands / N",
    )
    ap.add_argument(
        "--trust-max",
        type=float,
        default=None,
        help="offset: past the ramp, trust keeps rising to this at --trust-max-hands",
    )
    ap.add_argument("--trust-max-hands", type=int, default=None, help="offset: see --trust-max")
    ap.add_argument(
        "--size-buckets",
        action="store_true",
        help="offset: keep the read facing a bet per size faced (1/2, 3/4, pot, bigger)",
    )
    ap.add_argument(
        "--size-prior",
        type=float,
        default=0.0,
        help="offset, with --size-buckets: a size with little data starts from the all-sizes "
        "read, weighing as this many chances (0: no read until the size has its own)",
    )
    ap.add_argument(
        "--fold-curve",
        action="store_true",
        help="offset: the read's fold share facing a bet follows the bet size, along one curve "
        "per opponent (apai.modeling.fold_curve)",
    )
    ap.add_argument(
        "--raise-reads",
        action="store_true",
        help="offset: read the opponent's answers to raises apart from his answers to bets, and let "
        "his raising hands call an all-in",
    )
    ap.add_argument(
        "--relative-reads",
        action="store_true",
        help="offset: apply the read as a change from each node's solved play, so the bot "
        "still answers big bets differently from small ones",
    )
    ap.add_argument(
        "--ci-level",
        type=float,
        default=None,
        help="offset: lock each node only to the edge of the read's confidence box at this level",
    )
    ap.add_argument(
        "--pf-reads",
        action="store_true",
        help="offset: in a flop solve, give the opponent the preflop range his preflop read "
        "implies (strength order) instead of the GTO range",
    )
    ap.add_argument(
        "--pf-reads-aggr",
        default="",
        help="offset, with --pf-reads: LOW,HIGH limits on the opponent's unbet postflop "
        "aggression; above LOW his read range blends back toward GTO, from HIGH on it is not "
        "used (e.g. 0.65,0.75; default: no limit)",
    )
    ap.add_argument("--offset-streets", default="flop,turn,river", help="offset: streets re-solved")
    ap.add_argument(
        "--later-cards", type=int, default=0, help="offset: river cards locked in a turn solve (0: none)"
    )
    ap.add_argument(
        "--offset-base-iters",
        default="",
        help="offset: iterations of the plain solve before the lock, e.g. flop=20 (default: as GTO)",
    )
    ap.add_argument(
        "--offset-resolve-iters",
        default="",
        help="offset: iterations of the re-solve with the lock, e.g. flop=30 (default: as GTO)",
    )
    ap.add_argument(
        "--no-beyond-tree",
        action="store_true",
        help="old behaviour for controls: a raise beyond the solved tree sends the hand to the rule fallback",
    )
    ap.add_argument(
        "--hand-seeds",
        action="store_true",
        help="reseed every agent before each hand, so two arms stay in step (tighter paired comparisons)",
    )
    ap.add_argument(
        "--save-hands",
        action="store_true",
        help="also write every hand (all cards, actions, payoffs, the GTO agent's per-hand counters) "
        "to <tag>.<opponent>.hands.jsonl, for analysis only; on --resume, keep the last line per hand",
    )
    ap.add_argument(
        "--river-jam-guard",
        type=float,
        default=None,
        metavar="SHARE",
        help="offset: jam the river on the read's word only with a hand that beats this share of all hands",
    )
    ap.add_argument(
        "--river-arms",
        default="live,gto",
        help="with --river-replays: live (the match's settings), gto (no river read), guard "
        "(live with --river-jam-guard 0.9)",
    )
    ap.add_argument(
        "--river-replays",
        type=int,
        default=0,
        metavar="N",
        help="offset: finish every hand that reaches the river with a read on N other river cards as well, "
        "once per arm of --river-arms, into <tag>.<opponent>.rivers.jsonl; the match itself "
        "is not changed (compare_rivers.py)",
    )
    ap.add_argument(
        "--start-at",
        default=None,
        help="resume: skip the opponents before this one, keeping each opponent's seed (and decks)",
    )
    ap.add_argument(
        "--checkpoint", type=int, default=50, help="decks between checkpoints (<tag>.<opponent>.partial.json)"
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue <tag>: keep finished opponents, pick a stopped one up from its last checkpoint",
    )
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.agent == "live":
        live = match_settings(live_parser().parse_args([]), args.stack / TableConfig().big_blind)
        ap.set_defaults(**live)
        args = ap.parse_args(argv)
        args.agent = live["agent"]
    if args.river_replays and args.agent != "offset":
        ap.error("--river-replays needs --agent offset")
    try:
        check_run(
            args.plan, args.decks, args.seed, args.opponents.split(","), args.hand_seeds and args.save_hands
        )
    except NoPlan as e:
        ap.error(str(e))
    return args


def play(args: argparse.Namespace) -> None:

    iters = {Street.FLOP: args.flop_iters, Street.TURN: args.turn_iters, Street.RIVER: args.river_iters}
    out_dir = args.out_dir or Path("experiments") / f"{dt.date.today():%Y%m%d}-gto-vs-bots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.tag}.json"
    report = {
        "settings": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "out_dir": str(out_dir),
            "gtopen_commit": PINNED_COMMIT,
            "human_v3": styles_id(),
        },
        "matches": [],
    }
    if args.resume and out.exists():
        report["matches"] = json.loads(out.read_text(encoding="utf-8"))["matches"]
    done = {m["opponent"] for m in report["matches"]}

    server = (
        nullcontext(GTOpenClient(args.gtopen_url)) if args.gtopen_url else GTOpenServer(threads=args.threads)
    )
    with server as client:
        names = args.opponents.split(",")
        first = names.index(args.start_at) if args.start_at else 0
        for k, name in enumerate(names):
            if k < first:
                continue
            common = dict(
                name="gto",
                seed=args.seed + k,
                iterations=iters,
                beyond_tree=not args.no_beyond_tree,
                pure_above=args.pure_above,
                exact_size=args.exact_size,
                flop_tree=TREES[args.tree][0],
                later_tree=TREES[args.tree][1],
                flop_library=FlopLibrary(args.flop_library) if args.flop_library else None,
            )
            tracker = None
            if args.agent == "offset":
                tracker = ReadTracker(
                    name,
                    refresh=args.refresh,
                    first_read=args.first_read,
                    by_size=args.size_buckets,
                    size_prior=args.size_prior,
                    fold_curve=args.fold_curve,
                    raise_reads=args.raise_reads,
                )
                settings = dict(
                    trust=args.trust,
                    later_cards=args.later_cards,
                    trust_ramp=args.trust_ramp,
                    trust_max=args.trust_max,
                    trust_max_hands=args.trust_max_hands,
                    ci_level=args.ci_level,
                    pf_reads=args.pf_reads,
                    pf_reads_aggr=aggr_limits(args.pf_reads_aggr),
                    relative_reads=args.relative_reads,
                    river_jam_guard=args.river_jam_guard,
                    base_iterations=street_ints(args.offset_base_iters),
                    resolve_iterations=street_ints(args.offset_resolve_iters),
                    **common,
                )
                streets = tuple(Street(x) for x in args.offset_streets.split(","))
                if args.river_replays:
                    gto = TurnKeeper(
                        client, tracker, offset_streets=streets, n_cards=args.river_replays, **settings
                    )
                else:
                    gto = OffsetGtoAgent(client, tracker, offset_streets=streets, **settings)
            elif args.agent == "trained":
                tracker = PlayerRead(name, TrainedRead.load())
                gto = TrainedGtoAgent(client, tracker, args.trust, args.trust_ramp, **common)
            else:
                gto = HeadsUpGtoAgent(client, **common)
            opp = make_agent(name, name=name, seed=args.seed + 100 + k)
            if args.bot_bet_sizes:
                opp.bet_sizes = [float(x) for x in args.bot_bet_sizes.split(",")]
            rivers = (
                RiverReplays(
                    gto,
                    opp,
                    lambda extra, tracker=tracker, settings=settings, streets=streets: RiverAgent(
                        client, tracker, **{"offset_streets": streets, **settings, **extra}
                    ),
                    args.river_arms.split(","),
                )
                if args.river_replays
                else None
            )
            if name in done:
                print(f"{name:8s} already in {out.name}, skipped", flush=True)
                continue
            # checkpoint: chips so far, agent counters and the read, every --checkpoint decks
            ck = out_dir / f"{args.tag}.{name}.partial.json"
            chips: list[int] = []
            spent = 0.0
            if args.resume and ck.exists():
                saved = json.loads(ck.read_text(encoding="utf-8"))
                chips, spent = saved["chips"], saved["seconds"]
                gto.stats.update(saved["agent_stats"])
                if tracker and saved.get("tracker"):
                    tracker.restore(saved["tracker"])
                print(f"{name:8s} resuming at deck {len(chips) // 2}", flush=True)
            start_deck = len(chips) // 2
            t = time.monotonic()

            hands_file = (
                (out_dir / f"{args.tag}.{name}.hands.jsonl").open("a", encoding="utf-8")
                if args.save_hands
                else None
            )
            rivers_file = (
                (out_dir / f"{args.tag}.{name}.rivers.jsonl").open("a", encoding="utf-8") if rivers else None
            )
            last_stats = dict(gto.stats)

            def on_hand(
                hist,
                chips=chips,
                tracker=tracker,
                ck=ck,
                gto=gto,
                t=t,
                spent=spent,
                name=name,
                hands_file=hands_file,
                last_stats=last_stats,
                rivers=rivers,
                rivers_file=rivers_file,
                deck_seed=args.seed + k,
            ):
                if rivers:  # before the tracker sees the hand: both arms use the read it was played with
                    for card, arm, again in rivers.play(hist, f"{deck_seed}/{len(chips)}"):
                        row = {"card": card, "arm": arm, **hand_record(again, len(chips), {}, {})}
                        rivers_file.write(json.dumps(row) + "\n")
                    rivers_file.flush()
                if tracker:
                    tracker.observe(hist)
                chips.append(hist.payoffs[hist.players.index("gto")])
                if hands_file:
                    now = dict(gto.stats)
                    hands_file.write(json.dumps(hand_record(hist, len(chips) - 1, now, last_stats)) + "\n")
                    hands_file.flush()
                    last_stats.clear()
                    last_stats.update(now)
                if len(chips) % (2 * args.checkpoint) == 0:
                    state = {
                        "opponent": name,
                        "chips": chips,
                        "seconds": spent + time.monotonic() - t,
                        "agent_stats": dict(gto.stats),
                        "tracker": tracker.state() if tracker else None,
                    }
                    tmp = ck.with_suffix(".tmp")
                    tmp.write_text(json.dumps(state), encoding="utf-8")
                    tmp.replace(ck)

            res = run_match(
                [gto, opp],
                TableConfig(n_players=2, starting_stack=args.stack),
                args.decks,
                seed=args.seed + k,
                on_hand=on_hand,
                start_deck=start_deck,
                hand_seeds=args.hand_seeds,
            )
            if hands_file:
                hands_file.close()
            if rivers_file:
                rivers_file.close()
            res.results["gto"] = chips
            res.summaries["gto"] = summarize(chips, res.config.big_blind, res.block_size)
            s = res.summaries["gto"].to_dict()
            stats = dict(gto.stats)
            row = {
                "opponent": name,
                "gto": s,
                "seconds": round(spent + time.monotonic() - t, 1),
                "fallback_share": round(stats.get("fallback", 0) / max(stats.get("decisions", 1), 1), 4),
                "agent_stats": {k2: round(v, 2) if isinstance(v, float) else v for k2, v in stats.items()},
                "gto_chips_per_hand": res.results["gto"],  # play order; blocks of 2 = one deck, both seats
            }
            if rivers:
                row["river_stats"] = {arm: dict(a.stats) for arm, a in rivers.arms.items()}  # last start only
            if tracker:
                row["read"] = {"refreshes": tracker.version, "counts": tracker.summary()}
            report["matches"].append(row)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"{name:8s} {s['bb_per_100']:+8.1f} bb/100  95% CI ±{s['ci95_bb_per_100']:.1f}  "
                f"hands {s['hands']}  fallback {row['fallback_share']:.1%}  {row['seconds']:.0f}s",
                flush=True,
            )
    print("wrote", out)


if __name__ == "__main__":
    main()

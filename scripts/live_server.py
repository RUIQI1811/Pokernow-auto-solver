"""Local suggestion server for the PokerNow userscript (suggest-only).

1. Install Tampermonkey in your own Chrome and add userscripts/apai-suggest.user.js.
2. Run this script; keep its window open.
3. Open your private PokerNow table in Chrome and sit down as usual. On your
   turn the table's top-left corner shows the benchmark's suggestion. You
   click every action yourself.

  python scripts/live_server.py --flop-library ../flop_library
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from apai.agents.offset_gto import aggr_limits
from apai.live.benchmark_agent import BenchmarkAgent
from apai.live.server import SuggestService, serve
from apai.solvers.flop_library import FlopLibrary
from apai.solvers.gtopen import GTOpenServer
from apai.solvers.postflop import TREES


def parser() -> argparse.ArgumentParser:
    """The live settings; scripts/try_live.py plays with the same ones."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--flop-library", type=Path, default=None)
    ap.add_argument("--refresh", type=int, default=200, help="hands between read updates")
    ap.add_argument(
        "--reads",
        type=Path,
        default=Path("live_reads.json"),
        help="each opponent's read is saved here and picked up on the next run",
    )
    ap.add_argument(
        "--first-read", type=int, default=50, help="early reads every N hands until --refresh (0: off)"
    )
    ap.add_argument(
        "--trust-ramp", type=int, default=200, help="reads from fewer than N hands get less trust (0: off)"
    )
    ap.add_argument(
        "--trust-max",
        type=float,
        default=0.6,
        help="past --trust-ramp, trust keeps rising to this at --trust-max-hands (0: stay at 0.3)",
    )
    ap.add_argument("--trust-max-hands", type=int, default=1000, help="see --trust-max")
    ap.add_argument(
        "--size-buckets",
        action="store_true",
        help="keep the read facing a bet per size faced (1/2, 3/4, pot, bigger)",
    )
    ap.add_argument(
        "--size-prior",
        type=float,
        default=0.0,
        help="with --size-buckets: a size with little data starts from the all-sizes read",
    )
    ap.add_argument(
        "--pf-reads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="flop solves give the opponent the preflop range his preflop read implies "
        "(docs/phase6-preflop-range.md; --no-pf-reads: the GTO range)",
    )
    ap.add_argument(
        "--exact-size",
        action="store_true",
        help="heads-up turn and river: when the opponent bets a size far from the tree's, solve "
        "again with his real size (docs/phase8-dynamic-size.md; did not pass its match)",
    )
    ap.add_argument(
        "--fold-curve",
        action="store_true",
        help="the read's fold share grows with the bet size, along one curve per opponent "
        "(docs/phase8-dynamic-size.md; did not pass its match)",
    )
    ap.add_argument(
        "--raise-reads",
        action="store_true",
        help="read the opponent's answers to raises apart from his answers to bets "
        "(docs/phase8-dynamic-size.md; did not pass its match)",
    )
    ap.add_argument(
        "--river-jam-guard",
        type=float,
        default=0.9,
        metavar="SHARE",
        help="heads-up river: jam on the read's word only with a hand that beats this share of all "
        "hands, else play GTO (docs/phase12-low-variance-compare.md; 0: off)",
    )
    ap.add_argument(
        "--trained-read",
        type=float,
        default=0.75,
        metavar="TRUST",
        help="heads-up at 40 to 400 big blinds: answer the read trained on hands of people, with this trust "
        "(docs/phase13-trained-read.md; 0: the counted read, as before)",
    )
    ap.add_argument(
        "--trained-ramp",
        type=int,
        default=200,
        help="--trained-read: plain GTO against a new opponent, the full trust after this many of his hands "
        "(0: the full trust at once, on the average person)",
    )
    ap.add_argument(
        "--read-start",
        choices=["people", "gto"],
        default="people",
        help="--trained-read: what a new opponent is taken for: the average person (with --trained-ramp), or GTO, with "
        "trust only as far as his own hands show that he does not play it (docs/phase14-gto-start.md)",
    )
    ap.add_argument(
        "--read-half-life",
        type=int,
        default=0,
        help="--read-start gto: a hand counts half after this many more hands (0: all count the same)",
    )
    ap.add_argument(
        "--pf-reads-aggr",
        default="0.65,0.75",
        help="LOW,HIGH limits on the opponent's unbet postflop aggression for --pf-reads: "
        "above LOW his read range blends back toward GTO, from HIGH on the GTO range "
        "(docs/phase6-preflop-range.md, Maniac; 'off': no limit)",
    )
    ap.add_argument(
        "--pure-above",
        type=float,
        default=0.8,
        help="play the top action for sure when the solve gives it at least this share (0: always draw)",
    )
    ap.add_argument(
        "--tree",
        choices=sorted(TREES),
        default="default",
        help="bet sizes (postflop.TREES); each needs a flop library built with the same --tree",
    )
    ap.add_argument(
        "--ring-saves",
        default="ring{n}-100bb",
        help="GTOpen preflop save per table size for 3+ players (docs/phase7-six-max.md); "
        "'off': heads-up only",
    )
    ap.add_argument(
        "--multiway-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="solve pots that three players see the flop of (docs/phase9-multiway-search.md; "
        "--no-multiway-search: the simple rule; four or more always get the rule)",
    )
    ap.add_argument("--log", type=Path, default=Path("live_server.log"))
    return ap


def live_agent(client, args: argparse.Namespace) -> BenchmarkAgent:
    return BenchmarkAgent(
        client,
        FlopLibrary(args.flop_library) if args.flop_library else None,
        args.refresh,
        reads_file=args.reads,
        first_read=args.first_read or None,
        trust_ramp=args.trust_ramp or None,
        pure_above=args.pure_above or None,
        tree=args.tree,
        trust_max=args.trust_max or None,
        trust_max_hands=args.trust_max_hands,
        by_size=args.size_buckets,
        size_prior=args.size_prior,
        pf_reads=args.pf_reads,
        pf_reads_aggr=aggr_limits(args.pf_reads_aggr),
        exact_size=args.exact_size,
        fold_curve=args.fold_curve,
        raise_reads=args.raise_reads,
        multiway_search=args.multiway_search,
        river_jam_guard=args.river_jam_guard or None,
        trained_read=args.trained_read or None,
        trained_ramp=args.trained_ramp or None,
        read_start=args.read_start,
        read_half_life=args.read_half_life or None,
        ring_saves=None if args.ring_saves == "off" else args.ring_saves,
    )


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(message)s")

    with GTOpenServer() as client:
        service = SuggestService(live_agent(client, args))
        httpd = serve(service, args.port)
        print(f"建议服务已启动（127.0.0.1:{args.port}）。在 Chrome 里打开牌桌即可，Ctrl+C 退出。", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            service.stop()
            httpd.shutdown()


if __name__ == "__main__":
    main()

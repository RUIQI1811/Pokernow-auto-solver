"""6-max duplicate matches: our agent in one seat, five rule bots in the others.

Every deck is dealt six times and the agents rotate one seat each time, so the hero
plays every position with the same cards. Run once per arm on the same --seed:

  # step 1 arm: plain GTO 6-max (needs the solved preflop, scripts/solve_ring_preflop.py)
  python scripts/ring_vs_bots.py --hero gto --preflop ring6-100bb --decks 500 --tag G6
  # control: a TAG bot in the hero's seat, same decks
  python scripts/ring_vs_bots.py --hero tag --decks 500 --tag TAG6

  # sparring partner: a third-party Pluribus re-implementation in any bot seat, or as the
  # hero for a reference (docs/sparring-sharingan.md; needs SHARINGAN_DIR and a blueprint)
  python scripts/ring_vs_bots.py --hero offset --lineups "strong=sharingan,tag,lag,nit,sharingan" \
      --sharingan-blueprint B-local-2e10.plcp --sharingan-sizing local --tag R6S

Output: <out-dir>/<tag>.json (per lineup and pooled hero bb/100, agent counters) and
with --save-hands <tag>.<lineup>.hands.jsonl (all cards, for analysis only).
Compare two arms with scripts/compare_ring.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from apai.agents import make_agent
from apai.agents.human_like import styles_id
from apai.agents.sharingan import SharinganAgent
from apai.core.types import Street
from apai.env import TableConfig
from apai.eval import run_match
from apai.eval.metrics import summarize
from apai.eval.plans import NoPlan, check_run
from apai.solvers.gtopen import PINNED_COMMIT, GTOpenClient, GTOpenServer
from apai.solvers.postflop import TREES
from apai.solvers.preflop import LazyPreflop
from apai.solvers.sharingan import SharinganServer

# bots fitted to people. Older runs used other bots under the same lineup names (G6, R6, TAG6 the original
# ones, later runs _v2): pass them with --lineups to compare with those.
LINEUPS = (
    "soft=station_v3,maniac_v3,passive_v3,nit_v3,station_v3;"
    "mixed=tag_v3,lag_v3,nit_v3,station_v3,maniac_v3;"
    "hard=tag_v3,tag_v3,lag_v3,lag_v3,nit_v3"
)
HERO = "hero"
SHARINGAN = "sharingan"


def parse_lineups(spec: str) -> list[tuple[str, list[str]]]:
    out = []
    for part in filter(None, spec.split(";")):
        name, bots = part.split("=")
        out.append((name.strip(), [b.strip() for b in bots.split(",")]))
    return out


def sharingan_stats(agents) -> dict:
    """Added up over the sharingan seats; since the last (re)start only, unlike the hero's."""
    total = Counter()
    for a in agents:
        if isinstance(a, SharinganAgent):
            total.update(a.stats)
    return {k: round(v, 3) for k, v in total.items()}


def hand_record(hist, index: int, stats: dict, before: dict) -> dict:
    return {
        "index": index,  # play order; index // n is the deck
        "players": hist.players,
        "button": hist.button,
        "hole_cards": {str(k): list(v) for k, v in hist.hole_cards.items()},
        "board": hist.board,
        "actions": [
            [a.street.value, a.seat, a.kind.value, a.amount, a.to_amount, a.all_in] for a in hist.actions
        ],
        "payoffs": hist.payoffs,
        "counters": {
            k: round(v - before.get(k, 0), 3)
            for k, v in stats.items()
            if isinstance(v, (int, float)) and v != before.get(k, 0)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--plan", default=None, help="the match in apai.eval.plans.PLANS that this run belongs to"
    )
    ap.add_argument(
        "--hero", default="gto", help="gto (step 1), offset (step 2, reads), or a rule bot name for a control"
    )
    # step 2 (--hero offset): defaults are the live heads-up settings (scripts/live_server.py)
    ap.add_argument("--trust", type=float, default=0.3)
    ap.add_argument("--refresh", type=int, default=200)
    ap.add_argument("--first-read", type=int, default=50)
    ap.add_argument("--trust-ramp", type=int, default=200)
    ap.add_argument("--trust-max", type=float, default=0.6)
    ap.add_argument("--trust-max-hands", type=int, default=1000)
    ap.add_argument("--no-pf-reads", action="store_true", help="offset: GTO preflop ranges for the villain")
    ap.add_argument("--pf-reads-aggr", default="0.65,0.75")
    ap.add_argument("--lineups", default=LINEUPS, help="name=bot,bot,...;name=...")
    ap.add_argument("--decks", type=int, default=500, help="decks per lineup; each is dealt once per seat")
    ap.add_argument("--stack", type=int, default=200, help="starting stack in chips (blinds 1/2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preflop", default="ring6-100bb", help="GTOpen preflop save to load (hero gto)")
    ap.add_argument("--flop-iters", type=int, default=60)
    ap.add_argument("--turn-iters", type=int, default=200)
    ap.add_argument("--river-iters", type=int, default=300)
    ap.add_argument("--tree", choices=sorted(TREES), default="default")
    ap.add_argument("--pure-above", type=float, default=None)
    ap.add_argument(
        "--multiway-search",
        action="store_true",
        help="depth-limited solve instead of the rule when 3+ see the flop (docs/phase9-multiway-search.md)",
    )
    ap.add_argument("--multiway-iters", type=int, default=200)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--gtopen-url", default=None)
    ap.add_argument("--sharingan-blueprint", default=None, help="strategy file for 'sharingan' seats")
    ap.add_argument(
        "--sharingan-sizing", default="medium", help="menu the file was trained with: medium, local or paper"
    )
    ap.add_argument("--sharingan-search", action="store_true", help="also its turn/river search (slow)")
    ap.add_argument("--no-hand-seeds", action="store_true", help="do not reseed agents before each hand")
    ap.add_argument("--save-hands", action="store_true")
    ap.add_argument("--checkpoint", type=int, default=25, help="decks between checkpoints")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    lineups = parse_lineups(args.lineups)
    n_players = 1 + len(lineups[0][1])
    try:
        bots = [b for _, table in lineups for b in table]
        check_run(
            args.plan, args.decks, args.seed, bots, args.save_hands and not args.no_hand_seeds, n_players
        )
    except NoPlan as e:
        ap.error(str(e))
    out_dir = args.out_dir or Path("experiments") / f"{dt.date.today():%Y%m%d}-ring-vs-bots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.tag}.json"
    report = {
        "settings": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "out_dir": str(out_dir),
            "gtopen_commit": PINNED_COMMIT,
            "human_v3": styles_id(),
        },
        "lineups": [],
    }
    if args.resume and out.exists():
        report["lineups"] = json.loads(out.read_text(encoding="utf-8"))["lineups"]
    done = {m["lineup"] for m in report["lineups"]}

    use_gto = args.hero in ("gto", "offset")
    if use_gto:
        server = (
            nullcontext(GTOpenClient(args.gtopen_url))
            if args.gtopen_url
            else GTOpenServer(threads=args.threads)
        )
    else:
        server = nullcontext(None)
    if args.hero == SHARINGAN or any(SHARINGAN in bots for _, bots in lineups):
        if not args.sharingan_blueprint:
            raise SystemExit("a 'sharingan' seat needs --sharingan-blueprint (docs/sparring-sharingan.md)")
        spar_server = SharinganServer(
            args.sharingan_blueprint, args.sharingan_sizing, search=args.sharingan_search
        )
    else:
        spar_server = nullcontext(None)

    with server as client, spar_server as spar:

        def bot(spec: str, name: str, seed: int):
            return SharinganAgent(spar, name, seed) if spec == SHARINGAN else make_agent(spec, name, seed)

        preflop = LazyPreflop.load(client, args.preflop) if use_gto else None
        for k, (lname, bots) in enumerate(lineups):
            if len(bots) + 1 != n_players:
                raise SystemExit(f"lineup {lname} needs {n_players - 1} bots")
            if lname in done:
                print(f"{lname:6s} already in {out.name}, skipped", flush=True)
                continue
            if use_gto:
                from apai.agents.offset_gto import aggr_limits
                from apai.agents.ring_gto import RingGtoAgent, RingOffsetGtoAgent

                common = dict(
                    name=HERO,
                    seed=args.seed + k,
                    flop_tree=TREES[args.tree][0],
                    later_tree=TREES[args.tree][1],
                    iterations={
                        Street.FLOP: args.flop_iters,
                        Street.TURN: args.turn_iters,
                        Street.RIVER: args.river_iters,
                    },
                    pure_above=args.pure_above,
                    multiway_search=args.multiway_search,
                    multiway_iterations=args.multiway_iters,
                )
                if args.hero == "offset":
                    hero = RingOffsetGtoAgent(
                        client,
                        preflop,
                        refresh=args.refresh,
                        first_read=args.first_read,
                        trust=args.trust,
                        later_cards=0,
                        base_iterations={Street.FLOP: 20},
                        resolve_iterations={Street.FLOP: 30},
                        trust_ramp=args.trust_ramp,
                        trust_max=args.trust_max,
                        trust_max_hands=args.trust_max_hands,
                        pf_reads=not args.no_pf_reads,
                        pf_reads_aggr=aggr_limits(args.pf_reads_aggr),
                        **common,
                    )
                else:
                    hero = RingGtoAgent(client, preflop, **common)
            else:
                hero = bot(args.hero, HERO, args.seed + k)
            others = [bot(b, f"{b}{j}", args.seed + 100 * (k + 1) + j) for j, b in enumerate(bots)]
            stats = getattr(hero, "stats", {})

            ck = out_dir / f"{args.tag}.{lname}.partial.json"
            chips: list[int] = []
            spent = 0.0
            if args.resume and ck.exists():
                saved = json.loads(ck.read_text(encoding="utf-8"))
                chips, spent = saved["chips"], saved["seconds"]
                stats.update(saved["agent_stats"])
                if saved.get("reads") and hasattr(hero, "restore_reads"):
                    hero.restore_reads(saved["reads"])
                print(f"{lname:6s} resuming at deck {len(chips) // n_players}", flush=True)
            start_deck = len(chips) // n_players
            chips = chips[: start_deck * n_players]
            t = time.monotonic()
            hands_file = (
                (out_dir / f"{args.tag}.{lname}.hands.jsonl").open("a", encoding="utf-8")
                if args.save_hands
                else None
            )
            last = dict(stats)

            def on_hand(
                hist,
                chips=chips,
                ck=ck,
                t=t,
                spent=spent,
                lname=lname,
                hf=hands_file,
                last=last,
                stats=stats,
                hero=hero,
            ):
                chips.append(hist.payoffs[hist.players.index(HERO)])
                if hasattr(hero, "observe"):
                    hero.observe(hist)
                if hf:
                    now = dict(stats)
                    hf.write(json.dumps(hand_record(hist, len(chips) - 1, now, last)) + "\n")
                    hf.flush()
                    last.clear()
                    last.update(now)
                if len(chips) % (n_players * args.checkpoint) == 0:
                    state = {
                        "lineup": lname,
                        "chips": chips,
                        "seconds": spent + time.monotonic() - t,
                        "agent_stats": dict(stats),
                        "reads": hero.reads_state() if hasattr(hero, "reads_state") else None,
                    }
                    tmp = ck.with_suffix(".tmp")
                    tmp.write_text(json.dumps(state), encoding="utf-8")
                    tmp.replace(ck)
                    s = summarize(chips, 2, n_players)
                    print(
                        f"  {lname} deck {len(chips) // n_players}: {s.bb_per_100:+.1f} ±{s.ci95_bb_per_100:.1f}",
                        flush=True,
                    )

            res = run_match(
                [hero, *others],
                TableConfig(n_players=n_players, starting_stack=args.stack),
                args.decks,
                seed=args.seed + k,
                on_hand=on_hand,
                start_deck=start_deck,
                hand_seeds=not args.no_hand_seeds,
            )
            if hands_file:
                hands_file.close()
            s = summarize(chips, res.config.big_blind, n_players).to_dict()
            st = {k2: round(v, 3) if isinstance(v, float) else v for k2, v in dict(stats).items()}
            row = {
                "lineup": lname,
                "bots": bots,
                "hero": s,
                "seconds": round(spent + time.monotonic() - t, 1),
                "fallback_share": round(st.get("fallback", 0) / max(st.get("decisions", 1), 1), 4),
                "mean_decide_seconds": round(st.get("decide_seconds", 0) / max(st.get("decisions", 1), 1), 3),
                "agent_stats": st,
                **({"sharingan_stats": spar_stats} if (spar_stats := sharingan_stats(others)) else {}),
                "hero_chips_per_hand": chips,
            }
            report["lineups"].append(row)
            out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(
                f"{lname:6s} {s['bb_per_100']:+8.1f} bb/100  95% CI ±{s['ci95_bb_per_100']:.1f}  "
                f"hands {s['hands']}  fallback {row['fallback_share']:.1%}  "
                f"{row['mean_decide_seconds']:.2f}s/decision  {row['seconds']:.0f}s",
                flush=True,
            )
    pooled = [c for m in report["lineups"] for c in m["hero_chips_per_hand"]]
    if pooled:
        p = summarize(pooled, 2, n_players).to_dict()
        report["pooled"] = p
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"pooled {p['bb_per_100']:+8.1f} bb/100  95% CI [{p['ci_low']:.1f}, {p['ci_high']:.1f}]")
    print("wrote", out)


if __name__ == "__main__":
    main()

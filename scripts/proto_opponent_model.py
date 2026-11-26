"""Phase 4 step 1 prototype: does Beta-binomial shrinkage estimate player stats well?

A population of rule bots with perturbed parameters (so the model cannot just
memorise six fixed bots) is split into a training pool and a test pool. For
every player:

* truth: its long-run frequency of each stat over ``--truth-hands`` hands
  against random opponents from the whole population (own deck seeds);
* observation: a separate stream of ``--obs-hands`` hands (other seeds).

The population prior is fitted on the training pool's truth counts only, then
test players are estimated from prefixes of their observation stream and
compared with raw frequencies. Heads-up, 100bb, public hand histories only.

  python scripts/proto_opponent_model.py --players 60 --tag proto
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gzip
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.agents import ARCHETYPES, RuleAgent
from apai.env import TableConfig
from apai.env.table import Table
from apai.features import hand_events
from apai.modeling import MixturePrior, fit_beta_binomial, fit_mixture, posterior

BASES = ["nit", "tag", "lag", "station", "maniac", "passive"]
PREFLOP = ["open_raise", "limp", "call_raise", "three_bet", "call_3bet", "four_bet"]
CHECKPOINTS = [20, 50, 100, 200, 500]
SEGMENT = 50  # hands against one opponent before switching


def make_population(n: int, seed: int, suffix: str = "") -> list[dict]:
    rng = random.Random(seed)
    pop = []
    for i in range(n):
        base = BASES[i % len(BASES)]
        a = ARCHETYPES[base + suffix]
        ch = {f: min(0.95, getattr(a, f) * rng.lognormvariate(0, 0.3)) for f in PREFLOP}
        ch["three_bet"] = min(ch["three_bet"], ch["call_raise"])
        ch["four_bet"] = min(ch["four_bet"], ch["call_3bet"])
        ch["bluff"] = min(0.9, a.bluff * rng.lognormvariate(0, 0.3))
        ch["looseness"] = a.looseness + rng.gauss(0, 0.04)
        ch["value_equity"] = a.value_equity + rng.gauss(0, 0.04)
        if a.ref_players:
            ch["fold_pressure"] = a.fold_pressure * rng.lognormvariate(0, 0.15)
        style = dataclasses.replace(a, name=f"p{i:03d}", **ch)
        pop.append({"id": i, "base": base, "style": dataclasses.asdict(style)})
    return pop


def play_stream(args: tuple) -> dict:
    """Hands of player ``i`` against random population members; returns per-hand stat events."""
    i, pop, hands, seed = args
    rng = random.Random(seed)
    from apai.agents.rule_based import Archetype

    styles = [Archetype(**p["style"]) for p in pop]
    table = Table(TableConfig(n_players=2, starting_stack=200))
    me = RuleAgent(styles[i], name="me", seed=seed)
    stream = []  # per hand: {stat: [hits, chances]}
    h = 0
    while h < hands:
        j = rng.choice([k for k in range(len(pop)) if k != i])
        opp = RuleAgent(styles[j], name="opp", seed=seed + 7919 * (h + 1))
        for _ in range(min(SEGMENT, hands - h)):
            seats = [me, opp] if h % 2 == 0 else [opp, me]
            hist = table.play_hand(seats, deck_seed=seed * 100_003 + h, button=0)
            ev: dict[str, list[int]] = {}
            for e in hand_events(hist.public_view()):
                if e.player == "me":
                    c = ev.setdefault(e.stat, [0, 0])
                    c[0] += e.hit
                    c[1] += 1
            stream.append(ev)
            h += 1
    return {"id": i, "stream": stream}


STATS: list[str] = []  # filled in main() from the training pool


def counts(stream: list[dict], upto: int | None = None) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for d in stream[:upto]:
        for stat, (k, n) in d.items():
            c = out.setdefault(stat, [0, 0])
            c[0] += k
            c[1] += n
    return {stat: (c[0], c[1]) for stat, c in out.items()}


def evaluate(prior_fn, truth, obs, train, test, base_of) -> dict:
    """RMSE, interval coverage and style accuracy of one prior family at each checkpoint."""
    K = np.array([[truth[i].get(s, (0, 0))[0] for s in STATS] for i in train], float)
    N = np.array([[truth[i].get(s, (0, 0))[1] for s in STATS] for i in train], float)
    prior = prior_fn(K, N)
    style_of = None
    if isinstance(prior, MixturePrior):
        r = prior.responsibilities(K, N)
        styles = sorted(set(base_of.values()))
        votes = np.zeros((prior.k, len(styles)))
        for t, i in enumerate(train):
            votes[:, styles.index(base_of[i])] += r[t]
        style_of = (styles, votes / np.maximum(votes.sum(1, keepdims=True), 1e-12))
    out = {}
    for cp in CHECKPOINTS:
        rows = {s: {"se": [], "se_raw": [], "cover": [], "cover_adj": []} for s in STATS}
        correct = []
        for i in test:
            c = counts(obs[i], cp)
            k = np.array([c.get(s, (0, 0))[0] for s in STATS], float)
            n = np.array([c.get(s, (0, 0))[1] for s in STATS], float)
            post = prior_post(prior, k, n)
            for j, s in enumerate(STATS):
                tk, tn = truth[i].get(s, (0, 0))
                if tn < 30:  # truth itself too uncertain to score against
                    continue
                pt = tk / tn
                mean, lo, hi = post[j]
                half = (hi - lo) / 2 / 1.96
                rows[s]["se"].append((mean - pt) ** 2)
                rows[s]["se_raw"].append(((k[j] / n[j]) if n[j] else post[j][0]) - pt)
                rows[s]["cover"].append(lo <= pt <= hi)
                rows[s]["cover_adj"].append(abs(mean - pt) <= 1.96 * np.sqrt(half**2 + pt * (1 - pt) / tn))
            if style_of is not None:
                styles, table = style_of
                probs = prior.responsibilities(k, n)[0] @ table
                correct.append(styles[int(np.argmax(probs))] == base_of[i])
        out[cp] = {
            s: {
                "rmse": float(np.sqrt(np.mean(v["se"]))),
                "rmse_raw": float(np.sqrt(np.mean(np.square(v["se_raw"])))),
                "coverage95": float(np.mean(v["cover"])),
                "coverage95_adj": float(np.mean(v["cover_adj"])),
            }
            for s, v in rows.items()
        }
        if correct:
            out[cp]["style_accuracy"] = float(np.mean(correct))
    return out


def prior_post(prior, k, n):
    if isinstance(prior, MixturePrior):
        return prior.posterior(k, n)
    return [posterior(p, k[j], n[j]) for j, p in enumerate(prior)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=60)
    ap.add_argument("--truth-hands", type=int, default=4000)
    ap.add_argument("--obs-hands", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--components", default="1,3,6,9")
    ap.add_argument("--bots", choices=["v1", "v2"], default="v2", help="v1: original rule bots")
    ap.add_argument("--tag", default="proto")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=None, help="reuse simulated streams from this file")
    args = ap.parse_args()

    t0 = time.monotonic()
    pop = make_population(args.players, args.seed, "" if args.bots == "v1" else "_v2")
    if args.cache and args.cache.exists():
        cached = json.loads(gzip.decompress(args.cache.read_bytes()))
        truth_streams, obs = cached["truth"], {int(i): v for i, v in cached["obs"].items()}
        truth_streams = {int(i): v for i, v in truth_streams.items()}
    else:
        jobs = [(p["id"], pop, args.truth_hands, 10_000 + args.seed * 1000 + p["id"]) for p in pop]
        jobs += [(p["id"], pop, args.obs_hands, 50_000 + args.seed * 1000 + p["id"]) for p in pop]
        with Pool(args.workers) as pool:
            res = pool.map(play_stream, jobs, chunksize=1)
        truth_streams = {r["id"]: r["stream"] for r in res[: len(pop)]}
        obs = {r["id"]: r["stream"] for r in res[len(pop) :]}
        if args.cache:
            args.cache.write_bytes(gzip.compress(json.dumps({"truth": truth_streams, "obs": obs}).encode()))
    truth = {i: counts(st) for i, st in truth_streams.items()}
    ids0 = [i for i in range(args.players) if (i // len(BASES)) % 2 == 0]
    STATS[:] = sorted(
        {s for i in ids0 for s, (_, n) in truth[i].items() if n > 0}
        - {
            s
            for s in {x for i in ids0 for x in truth[i]}
            if np.median([truth[i].get(s, (0, 0))[1] for i in ids0]) < 30
        }
    )
    # vpip@ / pfr@ are sums of the finer open / limp / defend / 3-bet counts; feeding both would
    # count the same decisions twice in a model that treats statistics as independent
    STATS[:] = [s for s in STATS if not s.startswith(("vpip@", "pfr@"))]
    print(f"{len(STATS)} statistics: {', '.join(STATS)}")
    ids = list(range(args.players))
    # alternate blocks of len(BASES) players, so every base style is in both pools
    train = [i for i in ids if (i // len(BASES)) % 2 == 0]
    test = [i for i in ids if (i // len(BASES)) % 2 == 1]
    base_of = {p["id"]: p["base"] for p in pop}

    families = {"beta": lambda K, N: [fit_beta_binomial(K[:, j], N[:, j]) for j in range(len(STATS))]}
    for c in map(int, args.components.split(",")):
        families[f"mix{c}"] = lambda K, N, c=c: fit_mixture(K, N, c, seed=args.seed)[0]
    report = {"settings": {k: str(v) for k, v in vars(args).items()}, "results": {}}
    for name, fn in families.items():
        report["results"][name] = evaluate(fn, truth, obs, train, test, base_of)
    report["statistics"] = list(STATS)
    report["truth"] = {
        str(i): {"base": base_of[i], **{s: list(truth[i].get(s, (0, 0))) for s in STATS}} for i in ids
    }
    report["seconds"] = round(time.monotonic() - t0, 1)

    out_dir = args.out_dir or Path("experiments") / f"{dt.date.today():%Y%m%d}-opponent-model-proto"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(report, indent=2))
    print("\nmean over statistics: RMSE model / RMSE raw frequency, and 95% coverage (truth-noise adjusted)")
    print(f"{'model':>7}" + "".join(f"{cp:>16}" for cp in CHECKPOINTS))
    for name, res in report["results"].items():
        cells = []
        for cp in CHECKPOINTS:
            scored = [s for s in STATS if res[cp][s]["rmse_raw"] > 0.005]  # skip near-constant stats
            ratio = np.mean([res[cp][s]["rmse"] / res[cp][s]["rmse_raw"] for s in scored])
            cov = np.mean([res[cp][s]["coverage95_adj"] for s in STATS])
            cells.append(f"{ratio:.2f} ({cov:.2f})")
        print(f"{name:>7}" + "".join(f"{c:>16}" for c in cells))
    best = max(
        report["results"], key=lambda m: report["results"][m][CHECKPOINTS[-1]].get("style_accuracy", 0)
    )
    print(f"\nper statistic, {best}: RMSE (coverage) / raw RMSE")
    for s in STATS:
        r = report["results"][best]
        print(
            f"{s:>22}"
            + "".join(
                f"{r[cp][s]['rmse']:>8.3f} ({r[cp][s]['coverage95_adj']:.2f})/{r[cp][s]['rmse_raw']:.3f}"
                for cp in CHECKPOINTS
            )
        )
    print("\nstyle accuracy")
    for name, res in report["results"].items():
        if "style_accuracy" in res[CHECKPOINTS[0]]:
            print(f"{name:>7}" + "".join(f"{res[cp]['style_accuracy']:>15.2f}" for cp in CHECKPOINTS))
    print(f"\n{report['seconds']}s, wrote {out_dir / (args.tag + '.json')}")


if __name__ == "__main__":
    main()

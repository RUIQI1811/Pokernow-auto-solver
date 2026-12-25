"""Phase 4 step 5: does the online model notice when a player changes style?

Population of perturbed v2 rule bots (heads-up, 100bb), training and test pools
kept apart. On the training pool: fit the priors, and set the change-test
threshold from players who never change (target: about one false alarm per
1000 hands). On the test pool: half the players keep their style for 800
hands, half switch to another style's parameters at hand 300. Four variants:
no forgetting, exponential forgetting, change detection, both.

  python scripts/exp_style_shift.py --tag shift
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.modeling import OpponentModel, fit_beta_binomial, fit_mixture
from apai.modeling.population import BASES, counts, make_population, play_stream

AFTER = [50, 100, 200, 400, 500]


def stream_arrays(stream, stats):
    idx = {s: j for j, s in enumerate(stats)}
    K = np.zeros((len(stream), len(stats)))
    N = np.zeros((len(stream), len(stats)))
    for h, d in enumerate(stream):
        for s, (k, n) in d.items():
            j = idx.get(s)
            if j is not None:
                K[h, j], N[h, j] = k, n
    return K, N


def run_model(model, name, K, N):
    """Feed a stream; return per-hand posterior means [hands, S] at the checkpoints we need and alarms."""
    means, alarms = {}, []
    for h in range(len(K)):
        if model.add_counts(name, K[h], N[h]):
            alarms.append(h + 1)
        if h + 1 in WANT:
            means[h + 1] = np.array([v[0] for v in model.profile(name).stats.values()])
    return means, alarms


WANT: set[int] = set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=120)
    ap.add_argument("--truth-hands", type=int, default=3000)
    ap.add_argument("--hands", type=int, default=800)
    ap.add_argument("--switch-at", type=int, default=300)
    ap.add_argument("--null-hands", type=int, default=1000)
    ap.add_argument("--components", type=int, default=6)
    ap.add_argument("--half-life", type=float, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="shift")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.monotonic()
    rng = random.Random(args.seed)

    pop = make_population(args.players, args.seed)
    ids = list(range(args.players))
    train = [i for i in ids if (i // len(BASES)) % 2 == 0]
    test = [i for i in ids if (i // len(BASES)) % 2 == 1]
    base_of = {p["id"]: p["base"] for p in pop}
    half = len(test) // 2
    stayers, switchers = test[:half], test[half:]
    target = {i: rng.choice([j for j in test if base_of[j] != base_of[i]]) for i in switchers}

    jobs = [(i, pop, args.truth_hands, 20_000 + i) for i in ids]
    jobs += [(i, pop, args.null_hands, 60_000 + i) for i in train]
    jobs += [(i, pop, args.hands, 90_000 + i) for i in stayers]
    jobs += [(i, pop, args.hands, 90_000 + i, target[i], args.switch_at) for i in switchers]
    with Pool(args.workers) as pool:
        res = pool.map(play_stream, jobs, chunksize=1)
    truth = {r["id"]: counts(r["stream"]) for r in res[: len(ids)]}
    null = {r["id"]: r["stream"] for r in res[len(ids) : len(ids) + len(train)]}
    obs = {r["id"]: r["stream"] for r in res[len(ids) + len(train) :]}

    stats = sorted(
        s
        for s in {x for i in train for x in truth[i]}
        if not s.startswith(("vpip@", "pfr@"))
        and np.median([truth[i].get(s, (0, 0))[1] for i in train]) >= 30
    )
    Kt = np.array([[truth[i].get(s, (0, 0))[0] for s in stats] for i in train], float)
    Nt = np.array([[truth[i].get(s, (0, 0))[1] for s in stats] for i in train], float)
    prior, _ = fit_mixture(Kt, Nt, args.components, seed=args.seed)
    base = [fit_beta_binomial(Kt[:, j], Nt[:, j]) for j in range(len(stats))]

    def p_true(i):
        return np.array([truth[i].get(s, (0, 1))[0] / max(truth[i].get(s, (0, 1))[1], 1) for s in stats])

    # threshold from players who never change: scores at every check after the warm-up
    scores = []
    for i in train:
        m = OpponentModel(prior, stats, base, threshold=None)
        K, N = stream_arrays(null[i], stats)
        for h in range(len(K)):
            m.add_counts("x", K[h], N[h])
            if h + 1 >= 2 * m.window and (h + 1) % m.check_every == 0:
                scores.append(m.change_score("x"))
    checks_per_1000 = 1000 / 25
    threshold = float(np.quantile(scores, 1 - 1 / checks_per_1000))

    variants = {
        "no forgetting": dict(half_life=None, threshold=None),
        f"forgetting (half-life {args.half_life:g})": dict(half_life=args.half_life, threshold=None),
        "change detection": dict(half_life=None, threshold=threshold),
        "both": dict(half_life=args.half_life, threshold=threshold),
    }
    WANT.update({args.hands} | {args.switch_at + a for a in AFTER if args.switch_at + a <= args.hands})
    report = {
        "settings": {k: str(v) for k, v in vars(args).items()},
        "statistics": stats,
        "threshold": threshold,
        "variants": {},
    }
    for vname, kw in variants.items():
        err_switch = {a: [] for a in AFTER if args.switch_at + a <= args.hands}
        err_stay, false_alarms, delays, detected = [], 0, [], 0
        for i in stayers:
            m = OpponentModel(prior, stats, base, **kw)
            means, alarms = run_model(m, "x", *stream_arrays(obs[i], stats))
            false_alarms += len(alarms)
            err_stay.append(np.abs(means[args.hands] - p_true(i)))
        for i in switchers:
            m = OpponentModel(prior, stats, base, **kw)
            means, alarms = run_model(m, "x", *stream_arrays(obs[i], stats))
            after = [a for a in alarms if a > args.switch_at]
            false_alarms += len(alarms) - len(after)
            if after:
                detected += 1
                delays.append(after[0] - args.switch_at)
            for a in err_switch:
                err_switch[a].append(np.abs(means[args.switch_at + a] - p_true(target[i])))
        hands_watched = len(stayers) * args.hands + len(switchers) * args.switch_at
        report["variants"][vname] = {
            "false_alarms_per_1000_hands": 1000 * false_alarms / hands_watched,
            "detected_share": detected / len(switchers),
            "median_delay_hands": float(np.median(delays)) if delays else None,
            "mean_abs_error_after_switch": {a: float(np.mean(v)) for a, v in err_switch.items()},
            "mean_abs_error_stayers_end": float(np.mean(err_stay)),
        }
    report["seconds"] = round(time.monotonic() - t0, 1)

    out_dir = args.out_dir or Path("experiments") / f"{dt.date.today():%Y%m%d}-opponent-model-proto"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(stats)} statistics, threshold log BF {threshold:.1f}")
    for vname, r in report["variants"].items():
        e = r["mean_abs_error_after_switch"]
        print(
            f"{vname:28s} false alarms/1000 {r['false_alarms_per_1000_hands']:.2f}  detected {r['detected_share']:.2f}"
            f"  delay {r['median_delay_hands']}  |err| after switch "
            + " ".join(f"{a}:{v:.3f}" for a, v in e.items())
            + f"  stayers end {r['mean_abs_error_stayers_end']:.3f}"
        )
    print(f"{report['seconds']}s")


if __name__ == "__main__":
    main()

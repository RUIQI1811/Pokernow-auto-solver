"""Phase 4 step 6: predict opponents' next action, out of sample.

Population of perturbed v2 rule bots (heads-up, 100bb), training and test pools
kept apart. The training pool gives the statistic prior (mixture of Betas) and
the per-component action tables; a separate training stream tunes the prior
strength alpha. Each test player is then followed hand by hand: every decision
is predicted from that player's earlier hands only, scored by log loss, and
the hand is added to the player's counts afterwards.

Models: population average; the player's own frequencies; shrinkage of own
frequencies toward the population (1 component); mixture model (K components,
the player's style posterior picks the tables) with and without own counts.

  python scripts/exp_action_model.py --tag actions
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from apai.modeling import fit_mixture
from apai.modeling.actions import ActionTables, PlayerActions, legal_mask, predict
from apai.modeling.population import BASES, counts, make_population, play_stream

RANGES = [(1, 20), (21, 100), (101, 500)]
ALPHAS = [2, 5, 10, 20, 50]


def stat_list(truth, train):
    return sorted(
        s
        for s in {x for i in train for x in truth[i]}
        if not s.startswith(("vpip@", "pfr@"))
        and np.median([truth[i].get(s, (0, 0))[1] for i in train]) >= 30
    )


def to_kn(c, stats):
    return np.array([c.get(s, (0, 0))[0] for s in stats], float), np.array(
        [c.get(s, (0, 0))[1] for s in stats], float
    )


def build_tables(prior, stats, truth, dec, train):
    tables = ActionTables(prior.k)
    for i in train:
        k, n = to_kn(truth[i], stats)
        r = prior.responsibilities(k, n)[0]
        for hand in dec[i]:
            for ctx, lab in hand:
                tables.add(ctx, lab, r)
    return tables


def follow(model, stream, decisions, stats):
    """Per-hand mean log loss of one player, predicted online."""
    kind, prior, tables, alpha = model
    k, n = np.zeros(len(stats)), np.zeros(len(stats))
    own = PlayerActions()
    idx = {s: j for j, s in enumerate(stats)}
    losses = []
    for counts_h, dec_h in zip(stream, decisions, strict=True):
        if kind == "raw":
            resp = None
        elif prior is None:
            resp = np.ones(1)
        else:
            resp = prior.responsibilities(k, n)[0]
        hl = []
        for ctx, lab in dec_h:
            if kind == "raw":
                m = legal_mask(ctx)
                c = (own.n.get(ctx, np.zeros(3)) + 0.5) * m
                p = c / c.sum()
            else:
                p = predict(tables, resp, own if kind != "noown" else None, ctx, alpha)
            hl.append(-np.log(max(p[lab], 1e-9)))
        losses.append(hl)
        for ctx, lab in dec_h:
            own.add(ctx, lab)
        for s, (kk, nn) in counts_h.items():
            j = idx.get(s)
            if j is not None:
                k[j] += kk
                n[j] += nn
    return losses


def range_mean(losses, lo, hi):
    vals = [x for hl in losses[lo - 1 : hi] for x in hl]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=120)
    ap.add_argument("--truth-hands", type=int, default=2000)
    ap.add_argument("--tune-hands", type=int, default=300)
    ap.add_argument("--hands", type=int, default=500)
    ap.add_argument("--components", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="actions")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.monotonic()

    pop = make_population(args.players, args.seed)
    ids = list(range(args.players))
    train = [i for i in ids if (i // len(BASES)) % 2 == 0]
    test = [i for i in ids if (i // len(BASES)) % 2 == 1]
    jobs = [(i, pop, args.truth_hands, 30_000 + i) for i in train]
    jobs += [(i, pop, args.tune_hands, 70_000 + i) for i in train]
    jobs += [(i, pop, args.hands, 110_000 + i) for i in test]
    with Pool(args.workers) as pool:
        res = pool.map(play_stream, jobs, chunksize=1)
    nt = len(train)
    truth = {r["id"]: counts(r["stream"]) for r in res[:nt]}
    truth_dec = {r["id"]: r["decisions"] for r in res[:nt]}
    truth_rdec = {r["id"]: r["role_decisions"] for r in res[:nt]}
    tune = {r["id"]: r for r in res[nt : 2 * nt]}
    obs = {r["id"]: r for r in res[2 * nt :]}

    stats = stat_list(truth, train)
    Kt = np.array([to_kn(truth[i], stats)[0] for i in train])
    Nt = np.array([to_kn(truth[i], stats)[1] for i in train])
    mix, _ = fit_mixture(Kt, Nt, args.components, seed=args.seed)
    one, _ = fit_mixture(Kt, Nt, 1, seed=args.seed)
    t_mix = build_tables(mix, stats, truth, truth_dec, train)
    t_one = build_tables(one, stats, truth, truth_dec, train)
    # same decisions, contexts split by role (preflop / aggressor / caller / limped) and situation
    r_mix = build_tables(mix, stats, truth, truth_rdec, train)
    r_one = build_tables(one, stats, truth, truth_rdec, train)

    def mean_loss(model, players, src, key="decisions"):
        allv = [x for i in players for hl in follow(model, src[i]["stream"], src[i][key], stats) for x in hl]
        return float(np.mean(allv))

    best = {}
    for name, kind, prior, tables, key in (
        ("shrink", "shrink", None, t_one, "decisions"),
        ("mixture", "mixture", mix, t_mix, "decisions"),
        ("shrink roles", "shrink", None, r_one, "role_decisions"),
        ("mixture roles", "mixture", mix, r_mix, "role_decisions"),
    ):
        scores = {a: mean_loss((kind, prior, tables, a), train, tune, key) for a in ALPHAS}
        best[name] = min(scores, key=scores.get)
        print(f"alpha for {name}: {scores} -> {best[name]}")

    models = {
        "population": ("noown", None, t_one, 1.0),
        "own frequencies": ("raw", None, None, None),
        "shrink to population": ("shrink", None, t_one, best["shrink"]),
        f"mixture {args.components}, style only": ("noown", mix, t_mix, 1.0),
        f"mixture {args.components} + own counts": ("mixture", mix, t_mix, best["mixture"]),
        "roles: shrink to population": ("shrink", None, r_one, best["shrink roles"]),
        f"roles: mixture {args.components} + own counts": ("mixture", mix, r_mix, best["mixture roles"]),
    }
    per_player = {}
    for name, m in models.items():
        key = "role_decisions" if name.startswith("roles:") else "decisions"
        per_player[name] = {i: follow(m, obs[i]["stream"], obs[i][key], stats) for i in test}

    ref = "population"
    report = {"settings": {k: str(v) for k, v in vars(args).items()}, "alpha": best, "results": {}}
    print(
        f"\nlog loss per decision (lower is better); difference vs {ref} with 95% CI over {len(test)} test players"
    )
    for name in models:
        row = {}
        for lo, hi in RANGES:
            vals = np.array([range_mean(per_player[name][i], lo, hi) for i in test])
            refv = np.array([range_mean(per_player[ref][i], lo, hi) for i in test])
            keep = ~np.isnan(vals) & ~np.isnan(refv)
            d = vals[keep] - refv[keep]
            se = d.std(ddof=1) / np.sqrt(len(d))
            row[f"{lo}-{hi}"] = {
                "log_loss": float(np.mean(vals[keep])),
                "diff_vs_population": float(d.mean()),
                "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
            }
        report["results"][name] = row
        print(
            f"{name:32s}"
            + "".join(
                f"  {r}: {v['log_loss']:.3f} ({v['diff_vs_population']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}])"
                for r, v in row.items()
            )
        )
    best_name = f"mixture {args.components} + own counts"
    report["paired_vs_best_model"] = {}
    print(f"\n{best_name} minus each other model (log loss, 95% CI over test players)")
    for name in models:
        if name == best_name:
            continue
        row = {}
        for lo, hi in RANGES:
            a = np.array([range_mean(per_player[best_name][i], lo, hi) for i in test])
            b = np.array([range_mean(per_player[name][i], lo, hi) for i in test])
            keep = ~np.isnan(a) & ~np.isnan(b)
            d = a[keep] - b[keep]
            se = d.std(ddof=1) / np.sqrt(len(d))
            row[f"{lo}-{hi}"] = [float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]
        report["paired_vs_best_model"][name] = row
        print(
            f"{name:32s}" + "".join(f"  {r}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for r, v in row.items())
        )
    report["seconds"] = round(time.monotonic() - t0, 1)
    out_dir = args.out_dir or Path("experiments") / f"{dt.date.today():%Y%m%d}-opponent-model-proto"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['seconds']}s")


if __name__ == "__main__":
    main()

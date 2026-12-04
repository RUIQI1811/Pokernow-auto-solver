# Phase 6: lock each spot only as far as the evidence goes

Ruiqi's idea (2026-12-03): raise how much we trust the read as the evidence grows, per
spot, from its confidence interval, instead of one trust that climbs with total hands.

`OffsetGtoAgent(ci_level=0.95)`: for every villain node with a read, take the read's 95%
box (Beta marginals of each cell's fold / passive / aggressive shares, the same cell the
read itself uses) and lock the node to the point of the box **closest to its solved
(GTO) strategy**:

* solved strategy already inside the box: the data cannot tell him from equilibrium, the
  node stays as solved (counted in `offset_gated_nodes`);
* box excludes it: the node moves only to the box edge, not to the observed mean;
* more hands, narrower box: the lock approaches the observed frequencies by itself.

GTOpen's trust dial (0.3) stays on top as the safety margin. The per-hand trust ramp is
not used in this arm: the box does that job per spot.

## Check (decided before running)

* Same deals (`--hand-seeds`), 200 decks (400 hands) per opponent, all 6 bots, seeds 0,
  10, 20. Benchmark settings as in docs/phase6-early-read.md plus:
  * `E` (live now): `--first-read 50 --trust-ramp 200`;
  * `C`: `--first-read 50 --ci-level 0.95`.
* Measure: paired C − E bb/100 over hands 51–400 (`--from-deck 25`), pooled over bots and
  seeds, CI over deck blocks; per bot as well, TAG and station named in advance.
* Switch live play to `C` if the pooled mean is above 0 and its 95% lower bound is
  ≥ −20 bb/100, with no agent crash. Otherwise keep `E`.

## Result (2026-12-04, all 3 seeds, run.log ALL_DONE 10:14 PT)

Paired C − E, hands 51–400, 3150 decks pooled: **−3.3 bb/100, 95% CI −37.7 to +31.2**.

* Hands 51–200: +5.6 ± 53.0; hands 201–400: −9.9 ± 45.3.
* Per bot (pooled ± 95%): nit +9.3 ± 75.0, TAG +6.0 ± 53.4, LAG −5.5 ± 79.7,
  station +35.0 ± 98.8, maniac −44.9 ± 116.2, passive −19.4 ± 68.5. Every interval
  contains 0 and every bot changes sign across seeds.
* Per seed: s0 +21.4 ± 63.7, s10 +11.9 ± 63.0, s20 −43.0 ± 51.6.
* Health: no crash (all non-zero exits were LOW_RAM watchdog stops, resumed); hole cards
  matched on every paired hand. C-s10 had 51 offset / 4 solve errors (fallback ≤ 1.4%,
  passive), other runs ≤ 1. C gated ~830–890 nodes per seed.

**Decision: pooled mean is below 0, so the rule keeps `E`.** Live stays on
`--first-read 50 --trust-ramp 200`; `ci_level` stays in the code, off by default.
Full numbers: PC `experiments\ci-locks\analysis.json`.

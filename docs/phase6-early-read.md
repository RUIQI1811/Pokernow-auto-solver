# Phase 6: earlier reads for live play

The benchmark forms its first read on an opponent after 200 hands (`refresh 200`).
Against a real person that is most of an evening, so live play stays plain GTO for a
long time. This change lets the read start earlier, with less trust while it rests on
few hands:

* `ReadTracker(first_read=50)`: reads at 50, 100, 150 and 200 hands, then every 200.
  Cells with fewer than 20 chances still have no read (unchanged).
* `OffsetGtoAgent(trust_ramp=200)`: trust = 0.3 × min(1, hands behind the read / 200),
  so 7.5% at 50 hands, 15% at 100, 22.5% at 150, 30% from 200 on.

Default stays off (`first_read=None`, `trust_ramp=None`) until the check below passes.

Live play also saves each opponent's read (`live_reads.json`, by name) after every hand
and picks it up on the next run. That part needs no check: with a saved read the agent
plays exactly as it would have without the restart.

## Check (decided before running)

Only hands 1–200 against each opponent differ between the arms (after 200 both play the
same read at full trust, apart from the path that led there).

* Arms, same deals (`--hand-seeds`), 100 decks (200 hands) per opponent, all 6 bots,
  seeds 0, 10, 20 (three independent 200-hand matches per bot):
  * `B`: benchmark (`--agent offset --trust 0.3 --refresh 200 --later-cards 0
    --offset-base-iters flop=20 --offset-resolve-iters flop=30`);
  * `E`: the same plus `--first-read 50 --trust-ramp 200`.
* Measure: paired E − B bb/100 over hands 51–200 (`scripts/paired_hands.py --from-deck 25`),
  pooled over the 6 bots and 3 seeds.
* Adopt for live play if the pooled 95% lower bound is ≥ −20 bb/100 (the same
  non-inferiority margin as the beyond-tree change) and no run crashes. Otherwise keep the
  first read at 200.
* Runs on Ruiqi's PC after the 200bb flop library finishes.

## Result (2026-12-03): adopted for live play

All 6 runs finished (experiments/early-read on Ruiqi's PC, analysis.json). Paired E − B
over hands 51–200, 18 opponent × seed pairs, 2,700 hands, CI over deck blocks:

| | E − B bb/100 | 95% CI |
|---|---:|---|
| **pooled** | **+113.0** | [+41.3, +184.7] |
| nit | +73.2 | [−44.0, +190.5] |
| tag | −89.0 | [−185.1, +7.1] |
| lag | −51.1 | [−190.0, +87.8] |
| station | +538.6 | [+242.7, +834.4] |
| maniac | +129.2 | [−50.2, +308.6] |
| passive | +77.0 | [−62.6, +216.6] |

Per seed: s0 +101.3 [−19.1, +221.6], s10 +62.6 [−57.6, +182.7], s20 +175.1 [+43.3, +306.9].

Lower bound +41.3 ≥ −20 and no agent crash (6 stops were the free-RAM watchdog, each
resumed from its checkpoint; offset_errors 0; 4 solve_errors, all in arm B), so early
reads are on for live play (`live_server.py --first-read 50 --trust-ramp 200`). Most of
the gain is the calling station. TAG was negative in all three seeds (−65, −80, −122)
and LAG in two of three: watch these on real tables. The bot default
(`gto_vs_bots.py`) is unchanged.

# Phase 6: the live config at 300bb and 500bb deep

## Why (2026-12-21)

Ruiqi's target tables are 1/2 with 200–1000 chip stacks (100–500bb). The 200bb test
(docs/phase6-deep-200bb.md, 2026-12-16) kept the live config: live − GTO +439 ±74 bb/100.
Nothing deeper than 200bb has been played. Ruiqi said "测更深的筹码" (2026-12-21).

What the live server does today above 200bb: the preflop tree is solved live per 10bb
bucket (`HeadsUpGtoAgent.stack_bucket_bb`, once per bucket per server run), and every flop
misses the flop library (it only holds 100bb and 200bb), so flops are solved live at the
match iterations. This test plays exactly that: **no 300/500bb flop library is built**. If
the deep results are good, a library is only a speed/quality upgrade and can come later.

Questions:

1. How does the live config do against the 6 bots at 300bb and 500bb (bb/100 per bot)?
2. Do the reads still help there? (Live vs plain GTO on the same deals.)
3. How slow is it (s/hand, flop solve seconds, first-hand preflop solve per bucket), and
   does anything break (solve errors, "tree too large", fallbacks)?

## Arms (same code: live-suggest at the 98ey6t head when started)

All: `--hand-seeds --save-hands`, 500 decks = 1000 hands per bot, bots
nit/tag/lag/station/maniac/passive, seeds 0 and 10, default tree, `--flop-library
flop_library` (no 300/500bb entries, so every flop is a live solve, as in the live server),
`--flop-iters 60 --turn-iters 200 --river-iters 300`.

| Tag | Stack | Agent |
| --- | --- | --- |
| `D300-L-sN` | 600 chips = 300bb | live config: `--agent offset --trust 0.3 --refresh 200 --later-cards 0 --offset-streets flop,turn,river --offset-base-iters flop=20 --offset-resolve-iters flop=30 --first-read 50 --trust-ramp 200 --trust-max 0.6 --trust-max-hands 1000 --pf-reads --pf-reads-aggr 0.65,0.75` |
| `D300-G-sN` | 300bb | plain GTO: `--agent gto` |
| `D500-L-sN` | 1000 chips = 500bb | live config (as above) |
| `D500-G-sN` | 500bb | plain GTO |

Same flags as the 200bb test, so D200-L/G and PFA/D100-G line up as references.
`--pure-above 0.8` stays off, as in every bot test.

PC: wrapper `apai-work\run_deep_more.py sN`, tasks `apai-deep-more-s0` / `-s10` (both seeds in
parallel, as for 200bb), order per seed D300-L, D300-G, D500-L, D500-G, out
`experiments\deep-more`. 300bb results come in about halfway.

## Measures

* Q1: D300-L and D500-L bb/100 per bot and pooled (95% CI), all hands.
* Q2: paired `D300-L − D300-G` and `D500-L − D500-G` per bot and pooled
  (`scripts/compare_runs.py`, `--from-deck 0` as in the 200bb test, since live play includes
  the hands before the first read).
* Q3: s/hand per arm, `solve_seconds_*` / `solves_*` / `preflop_solves`, `solve_errors`,
  `fallback`, wrapper retries.
* Context: share of hands with a ≥50bb postflop bet and how they did; the edge in stacks per
  100 hands next to 100bb (2.0) and 200bb (2.2).

## Rule (decided before running)

Usual rule, judged per depth on Q2: **the live config is kept at a depth if pooled
`L − G` mean > 0 and its 95% lower bound ≥ −20 bb/100, with no crash.** If a depth fails,
the live server should fall back to plain GTO (or a lower trust) above the deepest depth
that passed, and the loss gets diagnosed by bot before any fix. Q1 and Q3 are reported, not
judged. If a run crashes repeatedly at 500bb (e.g. VRAM), 300bb is still judged and the
500bb failure is reported as a Q3 finding.

Known bias: the bots' rules don't change with depth (a station calls whatever the stack),
so deep stacks favour exploiting them more than real players would allow.

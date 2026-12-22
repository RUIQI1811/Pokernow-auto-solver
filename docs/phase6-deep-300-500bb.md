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

## Result: 300bb (2026-12-21)

Ran 2026-12-21 11:29 → 19:06 PT on the new PC (live-suggest 754aeb3), both seeds in parallel,
no crash, no retries. D300-L took ~4.3–4.5 h per seed, D300-G ~3.1 h (no library: every flop
is a live solve). Fallbacks in D300-L: 6 in 12,000 hands.

**Q2 (rule): `D300-L − D300-G` = +694.8 ±114.8 bb/100 (bootstrap 582..813), s0 +762, s10 +627
→ RULE MET, live config kept at 300bb.** Per bot: nit +86 ±187, tag +254 ±190, lag +285 ±217,
station +2731 ±423, maniac +551 ±328, passive +262 ±226 (all positive; nit not significant,
nit s0 −78).

In stacks per 100 hands the edge is 2.3 (100bb 2.0, 200bb 2.2).

Postflop bets ≥50bb: live 1323 hands winning 110.7k chips vs GTO 242 hands winning 17.4k chips
(station alone 57.0k for live).

Raw absolute bb/100 (mean of the two seeds): live nit +38, tag +355, lag +456, station +2822,
maniac +1059, passive +406; GTO nit −49, tag +102, lag +171, station +91, maniac +509.


## Result: 500bb (2026-12-22)

Ran 2026-12-21 18:52/19:06 → 12-22 03:39 PT, no crash, no retries. D500-L took ~4.7–5.2 h per
seed, D500-G ~3.4–3.8 h. Fallbacks: D500-L 9 in 12,000 hands, D500-G 9; no solve errors.

**Q2 (rule): `D500-L − D500-G` = +1199.6 ±187.0 bb/100 (bootstrap 1019..1391), s0 +1286,
s10 +1113 → RULE MET, live config kept at 500bb.** Per bot: nit +168 ±283, tag +369 ±297,
lag +382 ±320, station +4426 ±706, maniac +1360 ±551, passive +493 ±369 (all positive; nit,
tag and lag not significant on their own).

In stacks per 100 hands the edge is 2.4 (100bb 2.0, 200bb 2.2, 300bb 2.3).

Postflop bets ≥50bb: live 1302 hands winning 182.3k chips vs GTO 239 hands winning 29.2k.

Raw absolute bb/100 (mean of the two seeds): live nit +115, tag +488, lag +685, station
+4680, maniac +2025, passive +683; GTO nit −53, tag +119, lag +303, station +255, maniac +665,
passive +190.

## Decision

Both depths pass the rule; the live server needs no change for 300–500bb stacks. Same caveat
as 200bb: the bots don't adapt to depth, so the deep edge (mostly from the station and maniac)
overstates what real players would give up. Nit is the one bot where the live config is not
clearly ahead at any depth. Files: PC `experiments\deep-more`.

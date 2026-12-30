# Phase 7: 6-max tables

Plan doc (Chinese, Ruiqi's copy): https://claude.ai/artifact/7SqY94iNL9isHoRTxxn3DY.
Ruiqi chose the staged plan on 2026-12-17: plain GTO first, then reads, then the live
server; 100bb first, 200bb after.

## What already handled more than two players

* Simulator (PokerKit, 2-9 players, duplicate dealing over every seat rotation) and the
  rule bots (their preflop fractions are 6-max ranges).
* PokerNow reader and hand tracker (any number of seats).
* GTOpen 1.7.1 (pinned): 2-9 player preflop; at a pot that two players take to the flop it
  exports both ranges for the heads-up postflop solver; 3-way postflop exists as a beta
  (`/api/mw/*`, not used yet).

Only our agents and the live server were heads-up only.

How often a flop is multiway among the bots (bot-vs-bot, 300 decks × 6 seats): of the hands
that reach the flop, about 75-85% are heads-up, 15-25% 3-way, 1-3% 4-way or more.

## Step 1: plain GTO 6-max (`RingGtoAgent`, `apai.agents.ring_gto`)

* **Preflop**: a 6-max 100bb game (UTG, HJ, CO, BTN, SB, BB; open 2.5bb, re-raise ×3, at
  most 4 raises, all-in always offered, **limps allowed**) solved once with
  `scripts/solve_ring_preflop.py` and kept as a GTOpen save (`ring6-100bb`). Runs load the
  save and read nodes as play reaches them (`LazyPreflop`); the full tree is 622k nodes /
  0.84 GB, too big to copy out like the heads-up one. Limps are in the tree because the bots
  limp (station 40% of hands); without them every limped hand would go to the fallback.
* **Two players see the flop**: the tree's exported ranges feed the same flop / turn / river
  live solves as heads-up (`HeadsUpGtoAgent` machinery, default tree). No flop library: the
  existing libraries hold blind-versus-blind ranges only. The in-position player is the one
  acting last postflop; the export's positions are checked against ours.
* **Three or more see the flop**: a rule on our share of the pot against each opponent's
  preflop range from the tree (`multi_range_equity`): bet 2/3 pot at ≥ 50%, raise pot at
  ≥ 70% facing a bet, call when the share beats the pot odds plus 3 points per extra
  opponent and 8 points per extra raise, never bluff. Reported separately (`multiway_*`).
* Off the tree (a size or line GTOpen has no node for, a table size the game was not solved
  for): the hand is finished by an equity rule and counted as `fallback`, as heads-up.
* Counters per run: decisions, `decide_seconds` (+ max, `slow_decisions` over 10 s),
  `flop_2way/3way/4way`, `fallback`, `export_mismatch`, `stack_mismatch`.

Cloud smoke test (2026-12-17, CPU GTOpen, a preflop stopped after 18 iterations, flop 10
iterations): 3 lineups × 8 decks × 6 seats, 0 fallbacks, preflop always from the tree; flop
solves 5-30 s on 4 CPU cores (the PC's GPU is the real timing).

## Step 1 check (decided before running)

* `python scripts/ring_vs_bots.py --hero gto --preflop ring6-100bb --decks 500 --seed 0
  --save-hands --tag G6` (default iterations: flop 60, turn 200, river 300; default tree).
  Lineups (5 bots each): mixed = TAG, LAG, Nit, Station, Maniac; soft = TAG, Nit, Station,
  Passive, Passive; hard = TAG, TAG, LAG, LAG, Nit. Every deck dealt 6 times, the hero in
  each seat; agents reseeded per hand so arms stay in step.
* Control: same command with `--hero tag --tag TAG6` (a TAG bot in the hero's seat).
* **Pass** when all of:
  1. pooled hero bb/100 over the three lineups has a 95% lower bound > 0 (blocks = decks);
  2. mean decision time ≤ 10 s (`decide_seconds / decisions`, PokerNow's timer);
  3. no crash.
* Reported, not part of the rule: `compare_ring.py TAG6.json G6.json` (hero − TAG, paired by
  deck), per-lineup results, fallback share, multiway share and its chips.
* If flop solves make decisions slower than 10 s, build flop libraries for the most common
  position pairs before the match instead of changing the rule.

## Step 1 result (2026-12-16 20:48–21:36 PT, new PC, GPU): PASSED

Preflop `ring6-100bb` solved on the GPU in 306 s (converged: gap 0.0078 bb at 350
iterations; 622k nodes). Unopened: UTG raises 15.3%, HJ 19.6%, CO 25.9%, BTN 37.6%; SB
limps 61.9% / raises 16.1%; open-jams 0%.

| Lineup | hero (G6) | TAG in hero seat (TAG6) | G6 − TAG6, paired by deck |
| --- | --- | --- | --- |
| mixed | +30.0 | +159.8 | −129.8 ± 98.1 |
| soft | +158.7 | +74.4 | +84.2 ± 77.0 |
| hard | +26.7 | +28.8 | −2.2 ± 63.5 |
| pooled | **+71.8 [+31.5, +112.0]** | +87.7 | −15.9 ± 46.8 |

bb/100, 500 decks × 6 seats per lineup (9000 hands per arm).

1. Pooled 95% lower bound +31.5 > 0: pass.
2. Mean decision 0.18 s (max 5.8 s): pass.
3. No crash: pass. 9 of 15,498 decisions went to the fallback (one solve error).

Reported only: hero − TAG is −15.9 ± 46.8 pooled, so plain GTO is not shown to beat a TAG
bot here; it loses clearly in the mixed lineup (station + maniac at the table, where a TAG
bot's simple value play earns more) and wins in the soft one. 3+-way flops (the equity
rule) made about +31 bb/100 of the pooled result. Not yet broken down hand by hand.

## Step 2: reads (`RingOffsetGtoAgent`)

Ruiqi chose step 2 on 2026-12-16 (after step 1 passed but tied with a TAG bot).

* One `ReadTracker` per opponent name, fed every finished hand at the table (public view);
  same cells as heads-up (preflop situations; postflop by role and situation). Settings are
  the live heads-up ones: trust 0.3, refresh 200, first read 50, trust ramp 200, trust max
  0.6 at 1000 hands, flop base 20 / re-solve 30 iterations, `--pf-reads` with aggression
  limits 0.65,0.75.
* Heads-up flops: the other player's read locks his postflop decisions and the trust dial
  bounds the re-solve, exactly as `OffsetGtoAgent` (same code through inheritance). With
  pf-reads his flop range comes from his preflop read along the hand's line;
  `preflop_read.situation` now also names 6-max spots (`vs_limp`, BB `bb_option` after
  folds or limps), heads-up names unchanged.
* Our own preflop and 3+-way pots: unchanged from step 1.

Cloud smoke (CPU GTOpen, small reads): flop/turn/river locks applied, read ranges used,
no fallback, no errors.

### Step 2 check (decided before running)

* Arm R6: `python scripts/ring_vs_bots.py --hero offset --preflop ring6-100bb --decks 500
  --seed 0 --save-hands --tag R6` (all other flags default: live settings above). Same
  seed, lineups and per-hand reseeding as G6, so the decks pair up.
* `python scripts/compare_ring.py G6.json R6.json` (R6 − G6, paired by deck, all decks).
* **Adopt** when all of: pooled paired mean > 0; its 95% lower bound ≥ −20 bb/100; mean
  decision ≤ 10 s; no crash.
* Reported, not part of the rule: per lineup (mixed is the one to watch: G6 − TAG was
  −130 there), R6 − TAG6, the same comparison from deck 9 on (about 50 hands, when the
  first reads arrive), fallback share, offset/pf-read counters.

## Step 2 result (2026-12-17, new PC, 78 min): ADOPTED

R6 hero: mixed +138.8 ±87.0, soft +334.6 ±87.6, hard +12.8 ±68.5, pooled +162.1 ±47.5
bb/100 (9000 hands).

| Lineup | R6 − G6 (all decks) | R6 − G6 (from deck 9) | R6 − TAG6 |
| --- | --- | --- | --- |
| mixed | +108.8 ± 48.3 | +110.8 ± 49.2 | −20.9 ± 99.8 |
| soft | +175.9 ± 58.0 | +179.2 ± 59.0 | +260.2 ± 86.3 |
| hard | −13.9 ± 51.2 | −14.1 ± 52.2 | −16.1 ± 75.2 |
| pooled | **+90.3 ± 30.6 [59.6, 120.9]** | +91.9 ± 31.2 | +74.4 ± 51.0 [23.4, 125.4] |

Rule: mean > 0 and lower bound +59.6 ≥ −20: pass. Mean decision 0.24–0.36 s (max 7.0 s):
pass. No crash; 6 fallbacks in 15,042 decisions. Bootstrap pooled [58.5, 120.5].

Counters (mixed / soft / hard): flop re-solves with locks 369 / 497 / 423, locked nodes
3378 / 4872 / 3537, read preflop ranges 294 / 502 / 455; maniac-style aggression limit
switched the read range off 74 times in mixed. With reads the agent now also beats the TAG
bot in the same seat (pooled +74.4, lower bound +23.4). The hard lineup (TAG×2, LAG×2,
Nit) stays flat.

## Later steps

* Live server (Ruiqi chose 2026-12-17; code done): `BenchmarkAgent(ring_saves=...)` /
  `live_server.py --ring-saves ring{n}-100bb` (default; `off` = heads-up only). With more
  than two players dealt in it plays `RingOffsetGtoAgent` from the save for that table
  size, with the same live settings and the same per-name reads file as heads-up; a table
  size without a save gets no suggestion. Reads at a ring table count every other player.
  The preflop save is reloaded automatically when a heads-up preflop solve took the
  server's preflop slot. Stacks: the preflop table is 100bb whatever the real stacks
  (postflop solves use the real ones).
* Table sizes on the PC (2026-12-21, all 100bb, limps allowed): 3 to 6 players with at most 4 raises, 7 with 3
  (with 4 the solve would have taken 12 to 20 hours), 8 and 9 with 2, so there is no 4-bet in their trees (the larger 9-player tree
  does not fit in the card's 16 GB). Only the 6-player table has been measured in matches.
* 200bb: solve `ring6-200bb`, rerun the checks. Not done.
* 3-way pots: done in docs/phase9-multiway-search.md, live since 2026-12-27. Four or more players on the flop still
  get the rule.

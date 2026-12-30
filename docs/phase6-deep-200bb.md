# Phase 6: the live config at 200bb deep

## Why (2026-12-15)

Ruiqi's target tables are 1/2 with 200–1000 chip stacks (100–500bb), but every Phase 5–6 test
ran at 100bb (`--stack 200`). The 200bb flop library for the default tree (lines 1-0, 2-1,
2-2-1, 1755 flops each) was built on 2026-12-02 and has never been used in a match. Ruiqi
picked "deep stacks" as the next step and said "测试 200bb".

Questions:

1. How does the live config do against the 6 bots at 200bb (bb/100 per bot)?
2. Do the reads still help at 200bb? (Live vs plain GTO on the same deals.)
3. Is that edge bigger or smaller than at 100bb?

## Arms (same code: live-suggest at dd915fd, PR #11 merged)

All: `--hand-seeds`, 500 decks = 1000 hands per bot, bots nit/tag/lag/station/maniac/passive,
seeds 0 and 10, default tree, `--flop-library flop_library` (holds 100bb and 200bb),
`--flop-iters 60 --turn-iters 200 --river-iters 300`.

| Tag | Stack | Agent |
| --- | --- | --- |
| `D200-L-sN` | 400 chips = 200bb | live config: `--agent offset --trust 0.3 --refresh 200 --later-cards 0 --offset-streets flop,turn,river --offset-base-iters flop=20 --offset-resolve-iters flop=30 --first-read 50 --trust-ramp 200 --trust-max 0.6 --trust-max-hands 1000 --pf-reads --pf-reads-aggr 0.65,0.75` |
| `D200-G-sN` | 200bb | plain GTO: `--agent gto` |
| `D100-G-sN` | 100bb | plain GTO: `--agent gto` |
| `PFA-sN` (exists) | 100bb | live config (the pf-aggr runs of 2026-12-14, same flags) |

`--pure-above 0.8` is on in the live server but was never in the bot tests; it stays off here
too so the numbers line up with earlier runs.

Per seed the PC runs D200-L, then D200-G, then D100-G (`apai-work\run_deep200.py sN`, tasks
`apai-deep200-s0` / `-s10` in parallel, out `experiments\deep200`).

## Measures

* Q1: D200-L bb/100 per bot and pooled (95% CI), all hands.
* Q2: paired `D200-L − D200-G` per bot and pooled (`scripts/compare_runs.py`, all hands,
  `--from-deck 0`, since live play includes the hands before the first read).
* Q3: paired `PFA − D100-G` (100bb) next to Q2.
* Context: share of hands with a ≥50bb postflop bet, and how often a solve misses the flop
  library (lines outside 1-0 / 2-1 / 2-2-1, e.g. 3-bet pots, are solved live; deeper stacks
  mean bigger trees and slower solves).

## Rule (decided before running)

Usual rule on Q2: **live config is kept at 200bb if pooled `D200-L − D200-G` mean > 0 and its
95% lower bound ≥ −20 bb/100, with no crash.** If it fails, the live server should fall back
to plain GTO (or a lower trust) above some depth until a fix is found, and the per-bot loss
gets diagnosed before 500bb work starts. Q1 and Q3 are reported, not judged.

## Result (2026-12-16)

Ran 2026-12-15 20:01 → 12-16 02:27 PT on the new PC (live-suggest dd915fd), no crash, no
retries. D200-L took ~4.7–4.9 h per seed (~1.9 s/hand, both seeds in parallel), D200-G ~50 min,
D100-G ~40–45 min. Library fallback ~0–0.1%.

**Q2 (rule): `D200-L − D200-G` = +439.3 ±74.1 bb/100 (bootstrap 367..514), s0 +465, s10 +413
→ RULE MET, live config kept at 200bb.** Every bot positive: nit +55 ±115, tag +151 ±133,
lag +184 ±133, station +1637 ±277, maniac +344 ±212, passive +266 ±143.

**Q3: `PFA − D100-G` (100bb) = +203.2 ±38.9** (nit +60, tag +97, lag +26, station +763,
maniac +157, passive +117). In stacks per 100 hands the edge is about the same (2.0 at 100bb,
2.2 at 200bb): the reads' edge grows in step with the money behind.

**Q1, absolute bb/100 (both seeds, all hands, 95% CI):**

| Run | nit | tag | lag | station | maniac | passive | pooled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| live 200bb (D200-L) | +63±123 | +233±149 | +321±176 | +1833±280 | +719±252 | +328±155 | +583±82 |
| GTO 200bb (D200-G) | +8±57 | +82±91 | +138±118 | +196±112 | +375±180 | +62±82 | +143±46 |
| live 100bb (PFA) | +58±62 | +157±80 | +86±95 | +884±140 | +395±145 | +180±86 | +293±44 |
| GTO 100bb (D100-G) | −2±39 | +60±66 | +61±76 | +121±71 | +238±121 | +63±53 | +90±31 |

Postflop bets ≥50bb: live made 1335 such hands at 200bb vs GTO's 257, and they won 77.8k bb
vs 16.2k bb (station alone 37.2k).

Caveat: the bots' rules don't change with depth (a station calls whatever the stack), so deep
stacks favour exploiting them more than real players would allow. Not a reason to change the
live server; real-hand checks matter more from here. Files: PC
`experiments\deep200` (L-minus-G-200.json, L-minus-G-100.json).

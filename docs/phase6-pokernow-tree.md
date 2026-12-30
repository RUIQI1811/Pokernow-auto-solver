# Phase 6: the PokerNow-buttons tree vs the default tree

Ruiqi (2026-12-05): suggest only sizes PokerNow has a button for, so every suggested bet is
one click. `TREES["pokernow"]` (src/apai/solvers/postflop.py): flop 1/2 pot (raise pot),
turn 1/2 and 3/4, river 1/2, 3/4 and pot, all in added on turn and river. The flop library
for it is `flop_library_pokernow` (100 bb, built 12-05). The default tree bets 1/3 on the
flop, 2/3 on the turn, 3/4 on the river.

Ruiqi (2026-12-08): run the comparison.

## Check (decided before running)

* Arm `N` = live settings now (the trust-max `T` arm: `--first-read 50 --trust-ramp 200
  --trust-max 0.6 --trust-max-hands 1000`, benchmark settings) with `--tree pokernow
  --flop-library flop_library_pokernow`. Same deals (`--hand-seeds`), 500 decks per bot,
  6 bots, seeds 0 and 10.
* Baseline `T` = the finished TM-T-s0 / TM-T-s10 runs (default tree, old 100 bb library).
* Measure paired N − T bb/100 over **all** hands (`--from-deck 0`: the tree differs from the
  first hand, reads or not), pooled over bots and seeds, CI over decks
  (`scripts/compare_runs.py`); per bot and per seed.
* Switch live to `--tree pokernow` if the pooled 95% lower bound is ≥ −20 bb/100 (one-click
  bets are worth a small cost) and there is no agent crash. Otherwise keep the default tree.
  Unlike the read changes, a mean slightly below 0 is acceptable here: the gain is
  convenience, not chips.

## Result (2026-12-09; PN-s0 ALL_DONE 05:49, PN-s10 05:44 PC time)

Paired N − T, all hands, 6000 decks (PC `experiments\pn-tree\N-minus-T.json`):

* **Pooled: −33.0 bb/100, 95% CI ±25.7** (bootstrap −58.5 to −7.2).
* Per seed: s0 −28.9 ± 38.1; s10 −37.1 ± 34.5.
* Per bot: nit +17.8 ± 45.8, tag −18.4 ± 51.7, lag −46.2 ± 60.7, station −64.8 ± 79.7,
  maniac −45.5 ± 85.5, passive −40.8 ± 40.5. Five of six negative.
* Speed: 0.75× the default tree's wall time (smaller flop bet, fewer turn/river nodes reached),
  except maniac (~1.0×).
* Health: one LOW_RAM watchdog stop per seed (23:44) and a CPU fallback of gto-server from
  ~02:30 to the 04:10 restart (infrastructure; see 57c722c); fallbacks ≤ 0.32%; every match
  1000 hands. No agent crash.

**Decision: the lower bound −58.7 is below −20, so live play keeps the default tree.** The
PokerNow sizes cost about 33 bb/100 against the bots; the default tree's 1/3-pot flop bet
and single turn/river sizes do better here than the one-click sizes.

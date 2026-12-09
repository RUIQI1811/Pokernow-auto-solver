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

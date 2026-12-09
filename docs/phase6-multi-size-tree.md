# Phase 6: a three-size tree vs the default tree

Ruiqi (2026-12-09), after the PokerNow-buttons tree lost: a full GTO solve changes its bet
size with the board, so give every street several sizes and let the solve choose. Sizes:
1/3, 3/4 and 5/4 pot on the flop, turn and river; no all-in action.

`TREES["multi"]` (src/apai/solvers/postflop.py):

* Turn and river (solved live): bets 33/75/125, raise pot, up to 2 raises, no all-in action.
* Flop tree (it runs to the river, so it must stay small): bets 33/75/125 and raise pot on the
  flop, one 3/4-pot bet on the turn and river. Those later streets are re-solved with all
  three sizes once they are reached.
* Raises keep one size (pot). Ruiqi named bet sizes; three raise sizes would grow the tree
  about 3× again.
* Bets that reach about 85% of the stack still become all in (GTOpen's threshold); there is
  just no separate all-in button.

The flop library for it is `flop_library_multi` (100 bb, the same 3 preflop lines as the
others), built on the new PC with `build_flop_library.py --tree multi`.

## Check (decided before running)

* Arm `M` = live settings now (the trust-max `T` arm: `--first-read 50 --trust-ramp 200
  --trust-max 0.6 --trust-max-hands 1000`, benchmark settings) with `--tree multi
  --flop-library flop_library_multi`. Same deals (`--hand-seeds`), 500 decks per bot,
  6 bots, seeds 0 and 10.
* Baseline `T` = the finished TM-T-s0 / TM-T-s10 runs (default tree, old 100 bb library).
* Measure paired M − T bb/100 over **all** hands (`--from-deck 0`), pooled over bots and
  seeds, CI over decks (`scripts/compare_runs.py`); per bot and per seed.
* Switch live to `--tree multi` if the pooled mean is > 0, the 95% lower bound is ≥ −20
  bb/100, and there is no agent crash. Otherwise keep the default tree. (This change is
  meant to win chips, so it uses the usual rule, not the non-inferiority rule of the
  PokerNow-tree check.)

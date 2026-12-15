# Phase 6: relative reads (apply a read as a change from the solved play)

## The problem (found 2026-12-14)

`apply_locks` sets every villain node of a cell to the same shares. The cell has no bet
size unless `--size-buckets` is on, so a read such as "folds 30% facing a flop bet" is
locked at a 1/3-pot node and at a 5/4-pot or all-in node alike. The bots, like real
players, use pot odds (`rule_based.py`: call when equity + looseness ≥ pot odds ×
fold_pressure), so they fold far more to big bets. The solver therefore thinks a big bet
gets called as often as a small one and is as safe for thin value.

This fits two earlier losses:

* Trust-max breakdown (12-07): nit and passive losses came from ~98 bb jams into small pots,
  using the fold rate measured against small probes.
* Three-size tree (12-14 diagnosis): flop bets moved from 1/3 to 5/4 pot, and hands the
  default tree folded went to showdown for −3798 bb.

Size buckets did not fix it (S −204, P −1.9 on the default tree; MAS − MA −11.7): with few
big bets, the big-size cells stay thin or lean on the all-sizes read.

## The change

`--relative-reads` (`locking.relative_targets`): per cell, take the solved shares
averaged over the cell's nodes, each weighted by how often it is reached (both players'
reach). Scale each node's own solved shares by `read / that average` per action group
(clipped to ×1/5..×5), then normalise. A villain who folds less than equilibrium folds less
at every size, but still more to big bets than to small ones; at the sizes that are actually
reached, the average still matches the read.

## Check (decided before running)

* Arm `RR` = the live settings (the trust-max `T` arm, default tree) + `--relative-reads`.
  Same deals, 500 decks per bot, 6 bots, seeds 0 and 10. Baseline is the finished
  TM-T-s0 / TM-T-s10.
* Paired RR − T over all hands, pooled, with the CI over decks (`scripts/compare_runs.py`).
* Switch live on if the pooled mean is > 0, the 95% lower bound is ≥ −20 bb/100, and there is
  no agent crash.
* Also report the ≥ 50 bb postflop bets and `scripts/diag_tree_loss.py` against T, for nit
  and passive (the jam losses).

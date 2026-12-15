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

## Result (2026-12-14, not adopted)

RR-s0 and RR-s10 finished 14:55 PT, 1000 hands per bot per seed, no crash (fallback 0–0.1%).
Paired RR − T, all hands, `compare_runs.py --from-deck 0` (bb/100, 95% CI):

| | RR − T |
|---|---|
| **Pooled** | **−87.7 ±30.1** (bootstrap −118.5..−58.3) |
| seed 0 / seed 10 | −102.9 ±44.7 / −72.5 ±40.4 |
| nit | −0.9 ±53.6 |
| tag | −66.3 ±54.7 |
| lag | −25.5 ±53.4 |
| station | −327.4 ±112.8 |
| maniac | −8.9 ±76.7 |
| passive | −97.2 ±71.2 |

Fails the rule (mean < 0, lower bound far below −20). Live stays on T; `--relative-reads` stays off.

Postflop bets/raises ≥ 50 bb: 1487 hands (+18753 bb) under T, 859 hands (+11747 bb) under RR,
about 42% fewer, worth ~7000 bb, matching the station and passive losses. Against nit the
jam count fell 126 → 40, but nit was not lost on before and is still flat (−0.9).

`diag_tree_loss` (T → RR, nit + passive): almost all loss is on the river in hands both arms
took to showdown (s0 −412, s10 −1577 bb), mostly vs passive. RR bets smaller or less for
value on the river; it is not bluffs getting caught.

Reading: the bots fold far less to big bets than equilibrium does, so keeping the solver's
own "fold more to bigger bets" shape (only rescaled) talks the agent out of its biggest value
bets. The flat absolute lock was closer to how these bots actually play. The nit/passive jam
losses from 12-07 are not fixed by this either (nit now flat on both arms).

PC files: `experiments\relative-reads\{RR-s0,RR-s10}.json`, `RR-minus-T.json`,
`diag\tree-loss-RR-s{0,10}.json`.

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

## Result (2026-12-10, stopped early)

Seed 0 finished (M-s0 ALL_DONE 18:21 PC time; one LOW_RAM stop, resumed). Paired M − T,
all hands, seed 0 only, 3000 decks (PC `experiments\multi-tree\M-minus-T-s0-only.json`):

* **Pooled: −159.7 bb/100, 95% CI ±60.3** (bootstrap −218.8 to −102.0).
* Per bot: nit −16.9 ± 94.4, tag −165.3 ± 113.8, lag +57.7 ± 124.1, station −584.6 ± 197.5,
  maniac −190.6 ± 193.6, passive −58.5 ± 124.1.
* Postflop bets of 50 bb or more: 259 hands for M vs 773 for T; against station M made
  about +3450 bb in them vs +10002 for T. The tree has no all-in action on the turn and river,
  so the agent stops getting stacks in for value; most of the loss is there.
* Speed: about 5.0 s/hand vs about 1.5 for the default tree (3 bet sizes plus raises on the
  live turn/river solves, and a 2.6× larger flop tree for the offset re-solve).

No second seed could lift the pooled mean above 0, so the check had already failed.
**Ruiqi chose to stop the test (seed 10 was ended at about 100 hands) and drop this
direction. Live play keeps the default tree.**

## Retry with all-in (plan, 2026-12-11)

Ruiqi (2026-12-11): allow all-in and try again. `TREES["multi_allin"]` = the same flop tree
(so the same `flop_library_multi`) and turn/river trees with bets 33/75/125, raise pot and an
all-in action (as the default tree has). Arm `MA` = T + `--tree multi_allin --flop-library
flop_library_multi`, tags MA-s0 / MA-s10, run one after the other. Same check as above
(paired MA − T over all hands, adopt if the pooled mean is > 0, the 95% lower bound is
≥ −20 bb/100 and there is no agent crash). Seed 0 is looked at first; if seed 0 alone makes a
pooled mean > 0 impossible, the run stops there, as before.

MA seed 0 (2026-12-11): MA − T −71.5 ± 51.3 bb/100 (bootstrap −122.4 to −20.9); tag −145.1,
maniac −211.0, station −136.2, passive −17.3, lag +70.5, nit +10.3. Bets of 50 bb or more back
to 697 hands vs T's 773 (the all-in action fixed that) but won less. MA-s10 paused at
Ruiqi's request (nit done, tag 291 hands). Note: M and MA ran with `--size-buckets` off, so
the read facing a bet was shared by all three sizes.

## Size reads with a prior on the three-size tree (plan, 2026-12-11)

Ruiqi (2026-12-11): someone who calls a 1/3-pot bet also tends to call bigger ones, so when
one size is seen, move the other sizes' reads part of the way too. That is `--size-buckets
--size-prior 10` (each size keeps its own read, which starts from the all-sizes read weighing
as 10 chances). On the default tree it was flat (P − T −1.9 ± 17.9); the three-size tree has
more distinct sizes, so it may matter more. Arm `MAS` = MA + `--size-buckets --size-prior 10`,
seed 0 first (tag MAS-s0), paired MAS − T over all hands, same adopt rule. Also reported:
MAS − MA on seed 0.

## Result: size reads with a prior (2026-12-12, seed 0)

MAS-s0 ALL_DONE 2026-12-12 09:59 PC time (paused twice by Ruiqi; nit decks 125–425 probably
ran on the CPU before a13a8fa, which costs time only). Paired, all hands, 3000 decks
(PC `experiments\multi-allin-sp\`):

* **MAS − T: −83.2 ± 52.1 bb/100** (bootstrap −135.4 to −32.8). Per bot: nit −8.9, tag −105.6,
  lag +32.9, station −110.7, maniac −215.0, passive −91.5.
* **MAS − MA: −11.7 ± 28.7** (bootstrap −40.7 to +17.7): sharing reads between sizes with a
  prior made no measurable difference on this tree.
* Bets of 50 bb or more: 643 hands for MAS vs 773 for T and 697 for MA.

**Decision: the check fails (mean < 0, lower bound below −20). Live play keeps the default
tree; size reads stay off.** The three-size tree loses about 70–80 bb/100 to the default tree
with or without size reads, mostly against tag, maniac and station.

## Why the three-size tree lost (diagnosis 2026-12-14, MA-s0 vs TM-T-s0)

`scripts/diag_tree_loss.py` and `scripts/diag_size_reads.py`, all hands (PC
`experiments\multi-allin\diag\`). Paired MA − T: −4288 bb over 6000 hands; turn −2816,
flop −739, river −733.

* **Flop sizing moved from 1/3 pot to 5/4 pot.** T bet the 1/3-pot size almost every time
  (station 277 hands, maniac 247). MA mostly bet 125% instead (station 235, maniac 158).
* **Against maniac, big flop bets got raised and folded.** Agent flop folds went from 174 to
  303. Hands T took to showdown that MA folded: 72 hands, −2558 bb. T's turn jam line (89
  hands, +3434 bb) mostly disappeared (35 hands, +668).
* **Hands T folded that MA took to showdown: −3798 bb overall** (about −36 bb a hand).
  Largest rows: none→allin and 33%→allin against station and tag.
* Likely mechanism (not proven): with `--size-buckets` off, the offset lock assumes the bot
  answers a 125% bet the way it answers a 1/3 bet, so bigger bets look free. With size reads
  on (MAS) the result did not change, so convergence on the larger tree is the other
  candidate. Offset lock nodes doubled at the same iteration budget; no exploitability
  numbers are recorded to check it.

# Phase 6: reads per bet size faced

The trust-max check (docs/phase6-trust-max.md) lost vs nit (−46.5) and passive (−31.3):
the breakdown (PC `experiments\trust-max\breakdown\summary.md`) put almost all of it on
~98 bb jams into 2–8 bb limped pots. The read cells counted fold / passive / aggressive
with no size, so a bot's fold rate against 1–2 bb probes was applied to a jam.

Ruiqi (2026-12-08): split by the PokerNow buttons, 50% / 75% / 100% (plus all in).

`ReadTracker(by_size=True)` / `--size-buckets`: postflop situations facing a bet or raise
carry the size faced, as a share of the pot before it:

| bucket | faced size |
|---|---|
| `@50` | < 0.625 pot (1/2-pot button; the default tree's 1/3 bet lands here) |
| `@75` | 0.625–0.875 pot |
| `@100` | 0.875–1.5 pot |
| `@allin` | ≥ 1.5 pot (overbets and jams into small pots) |

A sized cell falls back only to the all-streets cell of the **same** size, never to another
size or to an unsized cell; with fewer than 20 chances there the node stays at GTO. The
villain's nodes in the solve get the same tag from the tree's chips (`villain_nodes(pot=)`).
Unsized situations (no_bet, donk, probe) are unchanged.

## Check (decided before running)

* Arm `S` = live settings now (`--first-read 50 --trust-ramp 200 --trust-max 0.6
  --trust-max-hands 1000`) plus `--size-buckets`. Same deals (`--hand-seeds`), 500 decks
  (1000 hands) per bot, 6 bots, seeds 0 and 10; benchmark settings as in the trust-max runs.
* Baseline `T` = the finished TM-T-s0 / TM-T-s10 runs (same settings, no size buckets).
* Measure paired S − T bb/100 over hands 51–1000 (reads start at 50; `--from-deck 25`),
  pooled over bots and seeds, CI over decks; per bot, with nit, passive and station named.
* Switch live to `S` if the pooled mean is above 0 and its 95% lower bound is ≥ −20 bb/100,
  with no agent crash. Otherwise keep `T`.
* Expectation, not a rule: nit / passive up, station roughly unchanged (its jams are value).

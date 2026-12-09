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

## Result (2026-12-08; SZ-s0 done 05:39, SZ-s10 ALL_DONE 06:04 PC time)

`scripts/compare_runs.py`, paired S − T, hands 51–1000 (decks 26–500), 6 bots × seeds 0, 10
= 5700 decks, hole cards matched on every hand (PC `experiments\size-reads\S-minus-T.json`).

* **Pooled: −204.3 bb/100, 95% CI ±38.9** (bootstrap −243.1 to −165.7).
* Per seed: s0 −198.4 ± 57.0; s10 −210.2 ± 53.1.
* Per bot: nit −43.4 ± 62.4, tag −138.2 ± 69.3, lag −127.5 ± 77.9, **station −652.4 ±
  136.4**, maniac −153.9 ± 113.1, passive −110.6 ± 86.0. Every bot negative, nit and
  passive included (the expectation was that they would gain).
* Agent's postflop bets/raises to ≥ 50 bb: T 1475 hands (+36 096 bb), S 782 hands
  (+7 182 bb). Fewer big bets, and far less won with them, against every bot.
* Health: no agent crash, every match 1000 hands, fallbacks ≤ 3 per match.

**Decision: the pooled mean is below 0, so live play keeps `T`; `--size-buckets` stays off.**
The loss is much larger than giving up the whole read would cost, so before any retry the
cause needs a look (likely candidates: sized cells too thin to pass `min_chances`, or the
size tagged on the solve's villain nodes not matching the size the bot actually faced).

## Why it lost (2026-12-08, `scripts/diag_size_reads.py`, PC `experiments\size-reads\diag-s*.json`)

Not a tagging bug: the sizes on both sides line up (the default tree's flop 1/3 bet lands in
`@50`, turn 2/3 and river 3/4 in `@75`, pot raises in `@100`, jams in `@allin`). The loss is
thin data at the big sizes:

* `@allin` (and most `@100`) cells reach 20 chances late or never: station's
  `turn/limped/facing_bet@allin` has 0 / 0 / 15 chances at hands 200 / 600 / 1000 (merged
  8 / 17 / 55). Without a read the node stays at GTO, while the `@75` nodes next to it carry
  the "calls everything" read, so the agent value-bets 3/4 pot instead of jamming.
* The bot only faces jams when the agent jams, so the read can't build itself up.
* Where the chips moved: hands where T jammed the turn and S bet 3/4 instead
  (`allin -> 75`) are the largest item against every bot, e.g. station s0 138 hands
  −5875 bb, s10 96 hands −2870 bb. Turn jams: station T 201 / S 35 hands (s0).
* S did fix part of the original problem (nit s0 `allin -> 75` +144 bb), but lost more
  elsewhere, including jams made with a sparse read (`50 -> allin` negative for every bot).

## Second try: sized reads that start from the all-sizes read (Ruiqi chose 2026-12-08)

`--size-prior K` (with `--size-buckets`): a size-split cell's read starts from the read over
all sizes (the cell `T` uses) and moves toward the counts at that size, the all-sizes read
weighing as `K` chances. A size never seen plays exactly as `T`; a size seen often plays its
own read. Without the all-sizes read (fewer than 20 chances) the sized cell is used alone, as
in the first try.

### Check (decided before running)

* Arm `P` = `S` plus `--size-prior 10`. Same deals, 500 decks per bot, 6 bots, seeds 0 and 10,
  same benchmark settings; baseline the same TM-T-s0 / TM-T-s10 runs.
* Measure paired P − T bb/100 over hands 51–1000 (`--from-deck 25`), pooled, per bot, per seed
  (`scripts/compare_runs.py`).
* Switch live to `P` if the pooled mean is above 0 and its 95% lower bound is ≥ −20 bb/100,
  with no agent crash. Otherwise keep `T`.
* Expectation, not a rule: nit / passive up a little (fewer jams once a few jams were called),
  station about unchanged (its jams are called, so the jam read stays "calls").

### Result (2026-12-08; PR-s0 ALL_DONE 20:00, PR-s10 ALL_DONE 20:53 PC time)

Paired P − T, hands 51–1000, 5700 decks (PC `experiments\size-prior\P-minus-T.json`):

* **Pooled: −1.9 bb/100, 95% CI ±17.9** (bootstrap −19.6 to +16.0).
* Per seed: s0 +0.7 ± 24.8; s10 −4.5 ± 25.8.
* Per bot: nit +26.4 ± 36.7, tag −36.8 ± 37.8, lag +7.2 ± 37.2, station −23.1 ± 55.1,
  maniac +1.1 ± 55.6, passive +13.7 ± 35.2. None significant.
* Agent's postflop bets ≥ 50 bb: nit T 126 hands −155 bb → P 112 hands +430 bb; station
  475 / 469 hands, about the same chips. The jam fix works where it was meant to, and the
  first try's collapse is gone.
* Health: one infrastructure stop (PR-s0 passive, gto-server refused the connection, resumed
  from deck 100); fallbacks ≤ 0.14%; every match 1000 hands. No agent crash.

**Decision: the pooled mean is not above 0, so live play keeps `T`** (`--size-buckets` and
`--size-prior` stay off). The change is a wash overall: small gains against nit and passive,
a small loss against TAG, none outside noise.

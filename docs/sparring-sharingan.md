# Sparring opponent: a third-party Pluribus re-implementation

Ruiqi asked on 2026-12-23 to try adding one of the unofficial Pluribus copies on GitHub.
Pluribus itself was never released. Use here: **simulation only**, a stronger 6-max opponent
than the rule bots. Nothing uses it by default and the live server cannot reach it.

## Which one

Read before running (2026-12-23). Only one ships a trained 6-max no-limit strategy under a
licence we can use:

| Repository | What is there | Licence | Verdict |
| --- | --- | --- | --- |
| [markokraemer/poker-sharingan](https://github.com/markokraemer/poker-sharingan) | Rust; trainer, blueprints for 6 players 100bb (28–187 GB), turn/river search, local HTTP server | Apache-2.0 | **used** |
| [PokerBotAI/pluribus](https://github.com/PokerBotAI/pluribus) = [whatsdis/pluribus](https://github.com/whatsdis/pluribus) | one file that is not valid Python (`compile` fails), "has not been tested" | none | no |
| [agnarbjoernstad/Pluribus](https://github.com/agnarbjoernstad/Pluribus) (was Agnar22) | Kuhn poker only; hold'em and search unticked in its roadmap | MIT | no |
| [zanussbaum/pluribus](https://github.com/zanussbaum/pluribus) | Kuhn and Leduc only | none | no |
| [fedden/poker_ai](https://github.com/fedden/poker_ai) | trainer, no strategy file in the repository, last push 2023 | GPL-3.0 | no |
| [conorarmstrong/noregrets](https://github.com/conorarmstrong/noregrets) | full 2–6 player engine; blueprints sold separately | MIT (code) | no strategy |
| [dberweger2017/CFR-NLHE-6max](https://github.com/dberweger2017/CFR-NLHE-6max) | released models are for 2 and 3 players | MIT, one dependency unclear | no 6-max |
| [c-heidt/pluribus-opponent-exploitation](https://github.com/c-heidt/pluribus-opponent-exploitation) | master's thesis: opponent exploitation inside the search | none | no code reuse; ideas only |

## What was added

* `scripts/build_sharingan.sh`: clone at the pinned commit `6a11d9b4e`, build. On Windows it
  first applies `scripts/sharingan-windows.patch` (upstream is Linux/macOS only: the patch adds
  file mapping and positioned IO, no strategy change).
* `apai.solvers.sharingan`: starts `sharingan-serve` on a free port of 127.0.0.1 (upstream's
  default listens on every interface) and talks to it. None of its code is copied into `src/`.
* `apai.agents.sharingan.SharinganAgent`: sends our cards, the board and the public history,
  plays the answer. Counts `blueprint`, `search`, `fallback`, `request_error`.
* `scripts/ring_vs_bots.py`: `sharingan` works in `--lineups` and as `--hero`.

What we read in its source: `sharingan-serve` opens one outgoing connection only with
`--arena-auth-url`, which we never set; hole cards are not logged.

## Limits

* Trained for 6 players at 100bb. 3–5 players are played as 6 with folded seats; heads-up has
  no matching entries. It never commits more than 150bb in a hand (its own guard).
* Its author measured trained attackers that beat it by +2,466 ± 75 mbb per hand (about
  247 bb/100), mostly through bet sizes it does not know. Our bets are often such sizes, so
  winning against it is not proof of strength. It does not adapt to anybody.
* Files: B-local 28.3 GB (`--sharingan-sizing local`), SHARINGAN-1 124.7 GB and SHARINGAN-2
  169.9 GB (`medium`). They are memory-mapped: disk is needed, RAM only makes it faster. The
  wrong sizing plays garbage without an error.

## Setup

```bash
scripts/build_sharingan.sh && export SHARINGAN_DIR=../poker-sharingan
# from huggingface.co/markokraemer/sharingan-1 (large files come from us.aws.cdn.hf.co):
#   buckets-200.tar                -> $SHARINGAN_DIR/data/buckets-200/
#   B-local-2e10.plcp.part-00, -01 -> cat into B-local-2e10.plcp
# and check SHA256SUMS.models / SHA256SUMS.parts
python scripts/ring_vs_bots.py --hero tag --lineups "s5=sharingan,sharingan,sharingan,sharingan,sharingan" \
  --sharingan-blueprint B-local-2e10.plcp --sharingan-sizing local --decks 500 --tag TAG-S5
```

Use the published bucket tables. Upstream says `build_buckets` rebuilds the same ones; ours
(4 cores) came out different in all three streets, and a strategy file read with other buckets
looks up the wrong hands without an error.

## Plumbing check (2026-12-23, cloud)

A throwaway `tiny` strategy (2M iterations, 3 minutes on 4 cores), so these say nothing about
strength: 3 lineups × 60 decks × 6 seats, 1,529 hero decisions, 0 refused, 0 fallback, about
1 ms per decision; search answers on turn and river. 40 decks each at 6 players 100bb, 3 players
100bb and 6 players 38bb: 0 refused, 0 illegal. The Windows build, run under Wine, gave the same
action and probabilities as Linux in 519 of 519 decisions.

## Strength check (decided before running)

Blueprint B-local, no search, in the cloud. 500 decks × 6 seats, seed 0, per-hand reseeding.

1. **S5**: each rule bot (tag, lag, nit, station, maniac, passive) in turn as `--hero` at a
   table of five Sharingan.
2. **S6 − TAG6**: `--hero sharingan` against the usual three lineups, minus `--hero tag` on the
   same decks (`compare_ring.py`).

**Worth keeping as a sparring opponent** when every rule bot has a mean below 0 in S5 and the
pooled 95% upper bound is below 0; at most 2% of its decisions are fallbacks; no crash.
S6 − TAG6 is reported, not part of the rule: Sharingan does not exploit weak bots, so a TAG bot
may well win more from them.

## Result (2026-12-23, cloud, B-local checked against its published sha256): PASSED

| Bot at a table of five Sharingan | 500 decks, seed 0 (the check) | 3000 decks, seed 1 (extra) |
| --- | --- | --- |
| tag | −19.3 ± 36.3 | −26.9 ± 15.8 |
| lag | −18.3 ± 49.7 | −60.4 ± 21.7 |
| nit | −13.3 ± 27.1 | −7.7 ± 11.0 |
| passive | −18.0 ± 32.8 | −27.2 ± 14.4 |
| station | −261.7 ± 78.9 | not run |
| maniac | −141.4 ± 104.5 | not run |
| pooled by deck | **−78.7 ± 37.7** | |

bb/100, 6 hands per deck. Every mean is below 0 and the pooled upper bound is −41: pass. No
crash, no refused request. The extra run was added after seeing the wide intervals of the first
one; it is not part of the rule. The nit's loss is not established in either run.

* **Fallbacks**: the server reports none, but it hides spots its file has no entry for. A copy
  built with a log line there counted 10 in 84,544 decisions (0.01%, worst run 0.03%).
* **S6 − TAG6** (reported only): mixed −142.0 ± 95.1, soft +4.8 ± 67.2, hard +21.2 ± 58.2, pooled
  −38.6 ± 43.5. Sharingan itself won +49.0 ± 31.4 against the usual lineups. As expected it
  does not punish weak bots: a TAG bot earns more at the mixed table (station and maniac).
* About 3 ms per decision on 4 cores with 15 GB RAM.

So it is a sound, harder opponent, not a better way to beat weak players. Not done: its
turn/river search, and our own agent against it (next section).

## Our own agent against it (approved by Ruiqi 2026-12-23; written before the run)

On Ruiqi's PC, scheduled task `apai-sharingan`, which waits until `apai-multiway` has finished
(`# ALL_DONE` or `# FAILED` in its log). Table: our seat and five Sharingan (B-local, no search),
6 players, 100bb, **1000 decks** × 6 seats, seed 0, `--save-hands`, default iterations. Three
heroes on the same cards:

* **R5** = `--hero offset` (the live 6-max settings: GTO plus reads),
* **G5** = `--hero gto` (no reads),
* **T5** = `--hero tag`, the usual reference bot.

This is a measurement, not a proposal: whatever comes out, nothing live changes without a new
question to Ruiqi. What we will say:

1. **How we do**: R5's bb/100 with its 95% interval. "Wins" if the interval is above 0, "loses" if
   it is below 0, otherwise "not distinguishable from break-even".
2. **Do the reads hurt against a strong player who has few leaks?** R5 − G5, paired by deck.
   Usual limit: fine if the 95% lower bound is ≥ −20 bb/100; below that it is a problem to look
   into for the live settings.
3. R5 − T5, paired by deck, for scale.

Also reported: decision time, fallbacks of both programs, crashes. Known limits: five copies of
one program are not a table of different strong players; all five reads see the same style;
and Sharingan has holes against bet sizes it does not know, so a win may come from those.

### Result (run on Ruiqi's PC, 2026-12-23 13:20–15:00 PT, commit `c90eec6`)

All three heroes finished their 6000 hands (1000 decks × 6 seats) without a crash.

| Hero | bb/100 | 95% interval |
|---|---|---|
| R5, live settings with reads | +1.6 | −27.3 .. +30.5 |
| G5, plain GTO | +5.0 | −19.4 .. +29.3 |
| T5, TAG bot | −22.9 | −48.3 .. +2.5 |

| Paired by deck | bb/100 | 95% interval |
|---|---|---|
| R5 − G5 (what the reads add) | −3.3 | −25.0 .. +18.4 |
| R5 − T5 | +24.5 | −11.8 .. +60.9 |
| G5 − T5 (not in the plan) | +27.9 | −5.8 .. +61.5 |

By the rules written before the run:

1. **How we do**: not distinguishable from break-even.
2. **Do the reads hurt**: the lower bound, −25.0, is below the −20 limit, so this **misses the
   limit** and counts as a point to look into. The mean is close to zero: the run does not show
   that the reads hurt, and it does not rule out a loss of up to 25 bb/100 either.
3. R5 − T5: ahead on average, but the interval includes 0.

Health: 0.58 s per decision for R5 (slowest 10.7 s, the only slow decision it counted) and
0.39 s for G5 (slowest 6.4 s). Fallbacks: 5 of 9886 decisions for R5, 7 of 10050 for G5.
Sharingan answered every decision from its strategy file (46.7k–47.9k per run).

**A look at point 2 in the saved hands** (done after seeing the result, so only a hint). R5 and G5
played 610 of the 6000 hands differently, and 509 of those ended with different chips. Split by the
street where they first differ: flop −5.1 ±14.4, turn −4.3 ±12.6, river +6.1 ±10.8. No single kind
of change is worth more than 4 bb/100. The gap is not concentrated in the early hands: the first
quarter of the run contributes −5.3 ±11.9 and the second half −5.2 ±14.3. This finds no specific
fault in the reads; the interval is wide because few hands differ and those are big pots.

**Are the reads here only noise?** (Ruiqi's question, 2026-12-25; also after the result.) The five
seats are the same program, so any difference between their five reads is luck. In R5 those
differences are no larger than chance (chi-square per degree of freedom 0.85 after 1000 hands, 0.63
after 6000), but one read can still be far off early: after 1000 hands the read of "caller folds to
a turn bet" ranged from 32% to 70% over the five. Pooled over the five and compared with our own
plain GTO in the same kind of spot (G5; multiway pots included, not the same hands or bet sizes):

* folding to a bet is close to ours (as preflop caller 51% against 53%, gap −2 ±4 points);
* betting is not: as the preflop raiser it bets 46% of its chances against our 59% (−13 ±4), and
  as the caller 14% against 20% (−6 ±2). The gap is the same after 1000 and 6000 hands.

So part of what the reads act on is noise and part is a real difference in style. A real difference
is not necessarily a mistake that can be exploited, and this match shows no gain from it.

**Decision**: nothing live changes. No further match is planned here; Sharingan stays available as
a strong sparring partner. The limits listed above apply: this is one opponent program copied
five times, and one seed.

# Phase 11: `_v3` bots fitted to people

Ruiqi, 2026-12-25 (NZ time): the bots should become more human as the research goes on, each with
its own fixed style (no adapting to the opponent), trained directly on hands of real people, one bot
per person where there is enough data. The bots only play in simulation. Live is unchanged.

## Data

HandHQ hands of "A Dataset of Poker Hand Histories" (doi:10.5281/zenodo.10796885, CC BY 4.0): online
no-limit hold'em, 1 to 26 July 2009, players under fixed anonymous ids.

* 2,968,429 heads-up hands from five rooms (iPoker left out: its logs mostly hide the stacks). Used here:
  effective stacks of 70 to 160 bb.
* The archive is 13.9 GB, but its table of contents and the last 7 of 60 blocks (1.9 GB, all of HandHQ) are
  enough. Hands with two players were then copied into one `.phhs` file per room.
* `scripts/human_styles.py` ranks every player with 300 hands or more by how loose and how aggressive he is and
  sorts the clear cases into six styles, 1,361 people, 1.21 million player-hands. Only sums per group are
  kept, no ids.

Limits: 2009 play is weaker and less aggressive than today's; the cards are known only if shown
down; online, not PokerNow with friends.

## How the bots work

`src/apai/agents/human_like.py`, numbers in `human_v3.json`. In each situation (street, preflop role, first to act or facing a
bet or raise, six size classes of the bet faced) the bot compares its equity with thresholds. `scripts/fit_human_bots.py`
lets the bots play each other and moves every threshold to the quantile that gives the measured shares of
folds, calls and raises. Bluff and slow-play rates are set so that the hands shown down after a
bet or a check are as often weak or strong as people's. Bet sizes are drawn from people's sizes; on
the turn and river better hands tend to bet bigger, as shown hands do.
Fitted at 100 bb. The six styles have two sets of numbers, heads-up and six-player table (below); the bots of single
people are heads-up only.

## How far off the `_v2` bots were

Folds, in % (people / `_v2` / `_v3`), all streets after the flop unless stated:

| style | facing a bet | facing a raise | bet over 1.3 pot | preflop jam |
|---|---|---|---|---|
| nit | 59 / 54 / 58 | 41 / 3 / 42 | 84 / 70 / 84 | 57 / 0 / 55 |
| tag | 50 / 37 / 50 | 43 / 5 / 44 | 79 / 56 / 88 | 56 / 0 / 60 |
| lag | 44 / 29 / 43 | 42 / 7 / 45 | 75 / 52 / 78 | 63 / 0 / 70 |
| station | 41 / 20 / 41 | 36 / 1 / 32 | 71 / 40 / 71 | 52 / 0 / 29 |
| maniac | 39 / 28 / 37 | 41 / 12 / 40 | 68 / 50 / 60 | 55 / 0 / 42 |
| passive | 51 / 41 / 50 | 37 / 1 / 35 | 78 / 46 / 76 | 58 / 0 / 53 |

* The `_v2` bots almost never fold to a raise and never to a preflop jam. People fold to about 4 raises in 10 and to
  more than half of the jams. So the `_v2` bots punish our own raises in a way people do not, and
  the phase 8 losses in hands where the fold curve raised and live did not may not carry over to people.
* Not used in the fit: hands that see a flop reach showdown 28 to 36% of the time for people, 45 to 66% for `_v2`, 31 to 37% for `_v3`.
* Weakest spot: preflop jams. They are rare at this depth, and the station (29% against 52%) and maniac are off.
* Mean gap between a `_v3` style and its group, all situations: 1.2 to 3.4 (maniac), 1.7 on average; `_v2`: 14 to 28 percentage points.

## One bot per person

The 40 people with the most hands (3,951 to 30,437 each) also get their own bot, `p01_v3` to `p40_v3`. Test before
fitting: the numbers from one half of a person's hands, with 30 decisions per situation from the nearest style
added, predicted the other half better than the style alone for all 40. The mean gap fell from 9.5 to 3.2 percentage
points. (The weight of 30 was picked on the same test, from 10 to 1000; 10 and 100 are almost as good.)
The fitted bots miss their own person by 3.1 points on average (about 3,900 simulated hands each, so partly noise).

## Six-player table

Same six styles at tables with six players dealt in; `ring` in `human_v3.json`, used as soon as more than two players are
dealt in. Situations before the flop carry the position; after the flop, situations with two or more opponents left
(called 3-way below) have their own thresholds.

* Fitted on PokerStars only: 3.47 million player-hands of 1,968 people. Checked on Full Tilt and Absolute
  Poker, 1.66 million player-hands of 1,269 people, which the fit never saw.
* Commands: `human_styles.py PS.phhs --seats 6 --min-hands 500`, then `fit_human_bots.py --seats 6` twice, 8 rounds of
  36,000 hands and 3 rounds of 150,000 (the second goes on from the first).

Shares in % (PokerStars / unseen rooms / `_v2` / `_v3`), after the flop:

| | nit | tag | lag | station | maniac | passive |
|---|---|---|---|---|---|---|
| 3-way: folds to a bet | 80/81/63/79 | 74/75/49/74 | 70/71/47/70 | 61/64/35/61 | 63/65/44/62 | 72/74/54/72 |
| 3-way: raises a bet | 6/5/3/6 | 8/8/5/8 | 9/9/6/9 | 6/6/1/6 | 11/11/10/10 | 6/6/2/7 |
| 3-way: folds to a raise | 81/83/29/78 | 78/82/39/73 | 77/81/35/74 | 74/80/39/71 | 74/78/37/73 | 79/81/42/75 |
| 3-way: bets when free | 20/21/23/22 | 29/31/33/31 | 29/31/42/31 | 22/23/17/22 | 35/34/60/36 | 18/20/17/19 |
| one opponent: folds to a bet | 67/68/40/65 | 57/59/25/55 | 51/53/20/50 | 46/49/12/48 | 44/46/18/45 | 58/60/29/59 |
| one opponent: folds to a raise | 38/41/2/43 | 43/46/3/45 | 41/43/3/41 | 27/34/0/30 | 38/44/7/42 | 32/37/0/32 |
| folds to a preflop jam | 61/58/2/57 | 58/57/0/60 | 56/53/1/60 | 62/58/1/64 | 52/52/0/54 | 58/55/1/59 |

* Mean gap to the unseen rooms over all situations: `_v3` 1.6 to 3.4 percentage points, the PokerStars people themselves
  1.3 to 3.4, `_v2` 10 to 31. So the bots are about as close to strangers as one room's players are to another's.
* 3-way folds by size of the bet (under 0.4 pot, up to 0.6, 0.85, 1.3, 2.2), mean of styles and streets: unseen people
  60/74/77/85/87, `_v3` 58/71/74/83/83, `_v2` 8/42/43/56/47.
* Not used in the fit: hands that see a flop reach showdown 23 to 30% (unseen people), 27 to 32% (`_v3`), 55 to 68% (`_v2`).
* Weak spots: 3-way river raises are rare (17 to 54 cases per bot in the check, 31 to 187 per style in the PokerStars
  data), and so are 3-way bets over 2.2 pot (`_v3` folds 66%, people about 95%). Tables of 3 to 5 or 7 to 9 use the
  six-player numbers of the same position name, which is not checked.

## Check (decided before running)

Do our reads still win against people-like bots? Ruiqi approved the run on his PC on 2026-12-25 (NZ time), after the
exact-size runs (XV, OV of phase 8) and before their safety run (XN).

* Six styles `nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3`, heads-up, 500 decks each, seeds 0 and 10, 100 bb,
  `--hand-seeds --save-hands`, `compare_runs.py --from-deck 25`.
* Arms: `G3` plain GTO (`--agent gto`), `L3` live settings. Same decks.
* Rule: L3 − G3 pooled paired mean > 0 with a 95% lower bound ≥ −20 bb/100 and no crash: the live reads stay. If not,
  tell Ruiqi and propose what to change; nothing in live changes by itself. If the whole interval is above 0 the
  reads clearly help, if it is below 0 they clearly hurt.
* Also reported: every style, hands with bets of 50 bb or more, and hands in which the agent raises after the flop.
* No fold-curve or raise-read arm: those variants are on hold.
* The heads-up numbers in `human_v3.json` are frozen before the runs. If they change later, all arms run again.

## Result (2026-12-28)

Run on Ruiqi's PC from d67b782 on 2026-12-24 and 25, 5,700 decks after deck 25. `L3` = live, `G3` = plain GTO.

| | L3 − G3, bb/100 |
|---|---|
| **pooled (the rule)** | **+3.6 ±28.0** (bootstrap −23.6 to +32.2) |
| seed 0 / seed 10 | −7.3 ±39.7 / +14.6 ±39.4 |
| nit / tag / lag | +32.4 ±50.6 / −60.8 ±56.1 / +40.5 ±65.9 |
| station / maniac / passive | +31.6 ±76.6 / +0.6 ±92.6 / −22.6 ±60.4 |

**Decision: the rule is not met.** The mean is above 0, but the lower bound is below −20. That is no proof that the reads
hurt. The match cannot tell live from plain GTO against people-like bots. Live is not changed by this.

**Health.** No crash; the GTO server fell back to the CPU once per seed and was restarted; 13 fallback decisions in
24,000 hands. 1.4 s per decision for live, 0.2 for plain GTO.

**The lead of live shrinks as the bots get more human.** Live − GTO at 100 bb: +203 ±39 on the old bots, +22.9 ±34.3 on `_v2`,
+3.6 ±28.0 on `_v3`. The leads at 200 to 500 bb were measured on the old bots only. All hands counted, plain GTO won
about 8 bb/100 against `_v3`, live about 11.

**What live does differently** (looked up afterwards, so hints only):

* It bets 50 bb or more after the flop in 1,083 hands, GTO in 266.
* Turn bets that become a jam: 271 hands, +15.8 ±11.8 bb/100. The bots fold to 73% of the all-in bets of live.
* Hands in which only live raises after the flop: 365 hands, −11.4 ±14.0. Only GTO raises: 188 hands, +9.6 ±9.2 for live.

**The live read is wrong about jams, and the read built in phase 8 is better there.** `scripts/diag_read_accuracy.py` on the
hands of `L3`; lower log loss is better:

| faced by the bot | real folds | live read | fold curve + raise reads | log loss live / other |
|---|---|---|---|---|
| bet | 44% | 46% | 45% | 0.915 / 0.919 |
| all-in bet | 73% | 51% | 77% | 0.695 / 0.549 |
| raise | 46% | 50% | 42% | 1.022 / 1.016 |
| all-in raise | 49% | 50% | 59% | 0.736 / 0.732 |

On the `_v2` bots `--fold-curve --raise-reads` did not win (phase 8), but those bots hardly fold to raises.

## Next check: the phase 8 read on the `_v3` bots (decided before running; Ruiqi said go on 2026-12-28)

* One new arm, `R3` = live + `--fold-curve --raise-reads`, same commit (d67b782), bots, decks, seeds and settings as `L3`.
* Rule: R3 − L3 pooled paired mean > 0 with a 95% lower bound ≥ −20 bb/100 and no crash, `--from-deck 25`. Then ask Ruiqi
  whether live changes. Otherwise live stays, and there are no more matches with this read.
* Also reported: R3 − G3, every style, bets of 50 bb or more, hands where the agent raises after the flop.
* Bias: the read was picked after a look at its accuracy (not at winnings) on these same decks, so a narrow pass
  needs new seeds.

## Result of the next check (2026-12-28)

Run on Ruiqi's PC from d67b782 on 2026-12-27 and 28, 5,700 decks after deck 25. `R3` = live + `--fold-curve --raise-reads`.

| bb/100 | R3 − L3 (the rule) | R3 − G3 |
|---|---|---|
| **pooled** | **−3.7 ±23.7** (bootstrap −27.1 to +20.5) | −0.0 ±23.3 |
| seed 0 / seed 10 | −21.6 ±35.1 / +14.2 ±31.7 | −28.9 ±33.8 / +28.8 ±31.9 |
| nit / tag | −2.6 ±36.1 / +21.8 ±58.3 | +29.8 ±46.1 / −38.9 ±46.2 |
| lag / station | −5.7 ±52.0 / −25.3 ±62.4 | +34.8 ±51.7 / +6.3 ±62.4 |
| maniac / passive | −38.6 ±80.7 / +28.2 ±48.6 | −37.9 ±80.2 / +5.7 ±47.2 |

**Decision: the rule is not met** (mean below 0, lower bound below −20). Live stays as it is, and as decided before the run
there are no more matches with this read. All hands counted, `R3` won about 8 bb/100, live 11, plain GTO 8: against
the `_v3` bots the three cannot be told apart.

**Health.** No crash, no fall back to the CPU, 15 fallback decisions in 12,000 hands. 2.2 s per decision (live 1.4), because
another training job shared the GPU. The run was stopped and started again twice (on 12-27 at Ruiqi's request, on 12-28
from outside the script); it continued from its checkpoints, and all 12,000 hands are there.

**What the read changed** (looked up afterwards, so hints only):

* All-in bets after the flop fell from 837 to 286, hands with a bet of 50 bb or more from 1,083 to 504 (GTO 266).
* Turn jams that became bets of half the pot to a full pot: 302 hands, −16.6 ±11.0 bb/100. The bots had folded to 73% of the jams of live.
* Hands with a raise after the flop: 923 (live 851). Only `R3` raises: 226 hands, 0.0 ±10.4. Only live raises: 154 hands, +10.5 ±8.8 for `R3`.
* On the hands of `R3` its own read is again better at all-in bets (real folds 62%, read 72%, log loss 0.606) than the
  live read (50%, 0.720), and no better at normal bets (0.928 against 0.918).

So a better guess of the folds to jams did not turn into more winnings. A match of this size cannot see gains below
about 25 bb/100; the four changes tested since phase 8 (fold curve, raise reads, exact size, this one) all ended within
5 bb/100 of zero. More matches of this kind will not settle such small differences.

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
Heads-up only, fitted at 100 bb.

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

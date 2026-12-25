# Phase 8: dynamic bet sizes (idea from OpenAI's GPT-Ada poker bots)

Asked by Ruiqi on 2026-12-23 (NZ time): can the "dynamic size" idea be used here?

## What was published (checked 2026-12-22)

Noam Brown (OpenAI) reported on X that GPT-Ada, an unreleased OpenAI model, built heads-up
no-limit bots in 48 hours. The post itself could not be opened from here; the figures come
from press reports of it ([poker.pro](https://www.poker.pro/poker-news/noam-brown-openai-gpt-ada-poker-bot-weekend-gto-wizard/),
[36kr](https://eu.36kr.com/en/p/4122634278883585),
[The Decoder](https://the-decoder.com/openais-gpt-ada-solves-a-research-problem-that-stumped-an-expert-for-years/)).

| 200 bb heads-up, no rake | bb/100 | 95% CI |
|---|---|---|
| Tidal7c vs GTO Wizard v2 (50,000 hands) | +2.1 | +0.2 to +3.9 |
| H6 vs Tidal7c | +0.2 | -0.4 to +0.8 |
| H6-Policy (CPU imitation of H6) vs GTO Wizard v3 | +1.3 | +0.1 to +2.5 |

* The idea: a value network estimates EV; its gradient with respect to the bet amount moves the
  candidate sizes while the search also updates the action frequencies.
* Tidal7c and H6 take about 2 s per decision on an NVIDIA GB200.
* All results are the author's own. There is no paper, code or weights. Brown says he plans to
  build an equally strong bot on a personal account and open-source it in the coming weeks.
* Related published work: [Brown & Sandholm 2014](https://ojs.aaai.org/index.php/AAAI/article/view/8832)
  (gradient on bet sizes during CFR, small games) and [RL-CFR, 2024](https://arxiv.org/abs/2403.04344).

GTOpen solves explicit trees and has no value network we can take a bet-size gradient from.
Trying several sizes and keeping the best EV does the same job on the river, where a solve
takes about 0.1 s on a CPU.

## What it would be worth here (probes, 2026-12-22)

Rivers after check / bet 2/3 / call on random boards, wide heads-up ranges, pot 23, stack 83,
GTOpen at our pinned commit, CPU. River only: nothing here measures the flop or turn.

**1. Against a GTO opponent: almost nothing** (`scripts/probe_dynamic_size.py --gto-only`,
30 rivers). Best single size over the live 75% + all-in menu: +0.05% of the pot out of
position, +0.19% in position. A 7-size menu: +0.01% and +0.30%.

**2. With flat reads it runs to tiny bets** (same script, 12 rivers, trust 0.6). A read says
"folds X% to a bet" with no size, so the solver believes an 8% bet folds out as many hands as
a 75% one: it picked 8% (the smallest offered) in 44 of 48 cases. The first version of this
probe scored that against a villain folding in proportion to pot odds. It now uses a villain
who folds the way the rule bots do (slope 1.3, step 2 below). Gains over live, % of the pot:

| hero, villain's fold to 75% | flat read believes | flat, really | curve read, really | curve read, live menu |
|---|---|---|---|---|
| OOP, 25% | +4.9 | +6.5 | +22.4 | +14.3 |
| OOP, 50% | +12.8 | +8.2 | +14.8 | +5.5 |
| IP, 25% | +6.7 | +1.6 | +9.1 | +6.7 |
| IP, 50% | +17.9 | -0.8 | +14.4 | +14.2 |

* Last column: same bet sizes as live, only the read changes. That alone is worth 5.5% to 14.3%
  of the pot on these rivers, so fixing the read comes before adding sizes.
* The curve read here has the prior's slope (1.0), not the villain's true 1.3.
* Out of position the curve read still picks 8% most of the time. The villain raises 5% at every
  size here, so small bets are rarely punished. The rule bots raise that way; real players may
  not. Raise shares by size are not modelled.
* This villain is made up to match the curve's shape. It shows the mechanism, not a win rate.

**3. Opponents' odd sizes cost us now** (`scripts/probe_offsize_reply.py`, 20 rivers). Live
answers an opponent's bet as if it were the nearest tree size (75% or all-in on the river).
EV given up each time the size is bet, against GTO play:

| opponent bets | answered as | should fold | we fold | loss, % of pot | rivers |
|---|---|---|---|---|---|
| 8% | 75% | 16% | 46% | 3.2 | 20 |
| 15% | 75% | 22% | 46% | 2.7 | 20 |
| 25% | 75% | 28% | 46% | 1.3 | 15 |
| 33% | 75% | 32% | 46% | 0.7 | 12 |
| 50% | 75% | 38% | 45% | 0.4 | 10 |
| 150% | 75% | 61% | 42% | 0.4 | 3 |
| 200% | all-in | 67% | 76% | 3.4 | 3 |

Rivers where the solver never leads for that size are left out, so the last rows are thin.

## Plan

1. **Opponent's real size in the tree** (`--exact-size`, coded, default off). See below.
2. **Folds that grow with the bet size** (`--fold-curve`, coded, default off). Match played
   2026-12-23: not adopted. See below.
3. **Free sizes for our own bets**, river first: a few sizes, keep the best EV under the
   fitted curve, never far below a size we have data near. Only after step 2 has passed its match.
4. **When Brown's bot is released:** check license, hardware and stack depth, then use it as a
   strong heads-up sparring partner and as a check on our GTO baseline.

Not planned: training our own value network. The three-size tree tests already lost
(docs/phase6-multi-size-tree.md), and the published edge (1 to 2 bb/100) is far below what our
matches resolve (about ±15 to ±50 bb/100).

## Step 1: `--exact-size`

Turn and river, heads-up. When the opponent opens the street's betting with a size more than a
factor 1.25 from every size the tree gives him (and it is not close to all-in), the street is
solved again from the same ranges with his real size in place of his tree size (all-in stays).
With a read, the lock is applied to the new solve as usual. The next street starts from the
ranges of that solve. If the new solve fails, the plain tree is solved again.

Not covered: the flop (the stored library has one size), odd raise sizes, and tables with more
than two players.

Cloud CPU check of the agent's own solve, 4 boards per row, no read, hero in position:

| street, bet | we fold, off | we fold, on | seconds off | seconds on |
|---|---|---|---|---|
| turn 8% | 32% | 0% | 1.6 | 3.6 |
| turn 25% | 32% | 13% | 1.7 | 3.5 |
| turn 150% | 32% | 59% | 1.9 | 3.2 |
| river 8% | 46% | 7% | 0.06 | 0.13 |
| river 25% | 46% | 23% | 0.07 | 0.13 |
| river 150% | 46% | 62% | 0.06 | 0.13 |

A short run against maniac with odd bet sizes (offset agent, reads on, stopped by a time limit
at 21 hands) solved again 7 times with no solver error and no rule fallback. That is too few
hands to say anything about winnings.

## Step 2: `--fold-curve`

Ruiqi (2026-12-23, NZ time): why does it still think the opponent folds the same to every size;
change that.

**What the bots really do** (`scripts/measure_fold_curve.py`, 30,000 hands per bot, random bet
sizes; share of first bets folded to, all streets):

| bot | 8% | 33% | 75% | 150% | 400% |
|---|---|---|---|---|---|
| station | 0% | 0% | 2% | 5% | 8% |
| nit | 0% | 2% | 2% | 16% | 27% |
| maniac | 0% | 2% | 11% | 16% | 33% |
| station_v2 | 0% | 4% | 20% | 41% | 62% |
| nit_v2 | 0% | 17% | 61% | 68% | 85% |
| passive_v2 | 0% | 14% | 47% | 66% | 81% |

The six bots of the usual match (no suffix) hardly fold to anything, so a flat read is nearly
right for them. The `_v2` bots fold to bets at rates tuned to common tracker values. On both
sets the logistic slope in pot odds is close to the same, 1.1 to 1.5.

**The model** (`apai.modeling.fold_curve`): logit of the fold share = level + slope × pot odds
of the bet. One slope per opponent, fitted to every bet he faced at any size; one level per
street / role / situation, pulled toward his average. With little data the slope stays near 1.0
(between the solver's 0.7 on rivers and the bots' 1.3) and it is never negative. The raise share
stays the all-sizes one. Each node of the solve is locked at the size it really faces, jams
included.

Why this should not fail like the earlier tries:

* size buckets (-204 bb/100, then -1.9 with a prior): each bucket needed its own data. Here a
  1/3 bet also informs the read against a jam;
* relative reads (-87.7): took the shape from the solver, which is not this opponent's. Here the
  slope is fitted to him.

**Does it predict better?** Same script with `--check`: reads built against tree-like sizes,
scored on random sizes. Mean error of the predicted fold share, averaged over nine sizes:

| hands seen | flat (live) | buckets + prior | curve |
|---|---|---|---|
| six usual bots, 100 / 300 / 1000 | 4.2 / 6.6 / 7.8% | 2.5 / 4.6 / 5.2% | 3.2 / 2.5 / 3.6% |
| six `_v2` bots, 100 / 300 / 1000 | 22.7 / 22.8 / 22.7% | 16.9 / 16.6 / 14.3% | 4.3 / 7.3 / 5.3% |

At 100 hands the buckets are a little better on the usual bots: the prior's slope expects some
folds to big bets that these bots do not make.

Reads saved before this change have no sizes. They load as if every bet had been the tree's size
on its street, and real sizes are added from then on.

## Check for step 2 (decided before running)

* `L` = live settings; `F` = `L` + `--fold-curve`. Same deals, 500 decks per bot, seeds 0 and 10,
  `--from-deck 25`.
* Usual six bots: `F` against the finished PFA-s0 / PFA-s10 runs (= `L`). Safety check, since
  these bots hardly fold.
* Six `_v2` bots (`--opponents nit_v2,tag_v2,lag_v2,station_v2,maniac_v2,passive_v2`): both arms
  are new. This is where folds depend on size.
* Adopt if on the `_v2` bots the pooled paired F - L is > 0 with a 95% lower bound ≥ -20 bb/100,
  on the usual bots the lower bound is ≥ -20 bb/100, and nothing crashes.
* Also report bets of 50 bb or more per arm, the number both earlier tries fell on.
* Bias to keep in mind: the bots' folds follow pot odds by construction, which suits this curve.
  Real players may not, so a pass here is not proof against people.
* Runs before step 1's match, so each change is judged alone.

## Result for step 2 (2026-12-23)

Run on Ruiqi's PC from f4c7fce, `F` minus `L`, paired by deck, `--from-deck 25`, seeds 0 and 10.

| set | F − L, bb/100 | bootstrap 95% | seed 0 | seed 10 | rule | met? |
|---|---|---|---|---|---|---|
| six `_v2` bots | **−0.9 ±29.4** | −30.2 to +28.6 | +4.7 ±40.6 | −6.4 ±42.5 | mean > 0, lower bound ≥ −20 | no |
| usual six | **−16.8 ±22.1** | −38.9 to +5.7 | −23.7 ±32.9 | −9.9 ±29.4 | lower bound ≥ −20 | no |

| bot | `_v2` bots | usual bots |
|---|---|---|
| nit | −3.7 ±31.3 | −29.6 ±38.7 |
| tag | −30.7 ±61.4 | −65.8 ±47.2 |
| lag | −50.6 ±71.7 | −0.8 ±55.7 |
| station | +37.6 ±87.2 | −4.8 ±50.1 |
| maniac | −40.7 ±102.6 | −8.7 ±83.4 |
| passive | +82.9 ±55.4 | +8.8 ±35.5 |

Only passive_v2 (better) and tag (worse) are outside their own interval, out of twelve.

**What changed in play.** Hands with a postflop bet of 50 bb or more: 1703 → 792 against the `_v2`
bots, 1292 → 898 against the usual six. First bets by the agent on a street, same hands as above:

| size (pot) | `_v2`: L, folded to | `_v2`: F, folded to | usual: L, folded to | usual: F, folded to |
|---|---|---|---|---|
| under 0.4 | 1500, 5% | 1513, 5% | 441, 0% | 437, 0% |
| 0.6 to 0.9 | 681, 38% | 1806, 44% | 234, 13% | 422, 14% |
| 0.9 to 1.6 | 188, 45% | 490, 41% | 137, 21% | 450, 32% |
| over 1.6 | 2192, 67% | 1500, 56% | 1881, 30% | 1670, 25% |

(The usual-bot counts were taken with the last 181 hands of F1-s0 against passive still to play.
The win rates above include them.)

So the curve did what it was built for: it moved bets from overbets and jams to 3/4 pot and
about pot. It did not win more. Against the `_v2` bots the big bets of `L` were already folded to 67% of
the time, so they were not a clear mistake. Why the better fold prediction brought no gain is
looked at in the next section.

**Health.** No crash or restart, no solve error, GPU the whole time (flop 1.4 to 1.5 s, turn 0.5 s,
river 0.1 s per solve). Fallback decisions in the four new `F` runs: 3 in 12,000 hands against
the `_v2` bots, 8 in the first 11,803 against the usual six; `L` had 3 in 12,000.

**Decision: not adopted.** Both conditions failed. `--fold-curve` stays in the code, default off, and
the live server is unchanged. The intervals are wide (±22 to ±29), so this does not show that the
curve is harmful, only that it did not reach the bar set in advance. Plan item 3 (free sizes for our
own bets) depended on this pass and is on hold.

## Why the curve did not win more (2026-12-23)

Asked by Ruiqi. All from the saved hands, no new match.

**Where the money moved.** Until the agent first acts differently, both arms play a hand the same
way, so each hand's F − L result can be booked on that first difference
(hands 51 to 1000, bb/100 over all hands). Against the `_v2` bots 75% of hands were identical, and:

| first difference | hands | F − L, bb/100 |
|---|---|---|
| both bet, another size | 618 | +7.8 ±12.7 |
| `L` raises, `F` calls, folds or checks | 204 | +4.9 ±12.1 |
| both raise, another size | 115 | +3.2 ±6.0 |
| `F` bets, `L` checks | 1011 | +1.2 ±13.2 |
| `L` bets, `F` checks | 498 | −2.1 ±10.1 |
| call or fold instead of the other | 224 | −2.2 ±12.3 |
| **`F` raises, `L` calls or folds** | **124** | **−13.5 ±9.4** |

The bet sizes the curve was built for may have gained a little. One group lost clearly: the hands
where the curve made the agent raise. (Seven groups were looked at, so one alone at this level is
a lead, not proof.)

**The read was wrong about raises.** `scripts/diag_read_accuracy.py` replays the matches and compares
the read in force with what the bot then did. Fold share, predicted and real, both arms together:

| the bot faces | `_v2`: real | live | curve | usual: real | live | curve |
|---|---|---|---|---|---|---|
| a bet | 28% | 30% | 26% | 14% | 17% | 13% |
| an all-in bet | 82% | 45% | 83% | 45% | 23% | 45% |
| a raise | 7% | 23% | 14% | 2% | 12% | 5% |
| **an all-in raise** | **21%** | 29% | **46%** | **12%** | 18% | **31%** |

Facing bets the curve is right. Facing raises it expects more than twice the real folds. All twelve bots
fold less to raises than the curve says. A player who is raised has just bet or raised himself, so his hand is stronger than average. Three
causes in the code:

1. the curve had one average level per opponent, so rarely seen raise cells were pulled toward his folds to bets;
2. a raise cell with fewer than 20 chances fell back to an all-streets cell that mixes bets and
   raises (**live has this too**);
3. facing an all-in, where he cannot raise, his raising share was spread over folding and calling. Those
   are his best hands and they call (**live has this too**).

**Fix: `--raise-reads`** (default off, works with and without the curve). Raises get their own average level
in the curve (prior: 1.0 ±1.0 lower in logit); a raise cell falls back only to other raises, and with
too few of those there is no read and the solved strategy stays; the raising share calls an all-in.

| log loss, lower is better | live | live + fix | curve | curve + fix |
|---|---|---|---|---|
| `_v2`: bet / all-in bet | 0.614 / 0.818 | 0.614 / 0.823 | 0.581 / 0.439 | **0.578 / 0.398** |
| `_v2`: raise / all-in raise | 0.968 / 0.508 | 0.821 / 0.515 | 0.880 / 0.702 | **0.784 / 0.441** |
| usual: bet / all-in bet | 0.470 / 0.734 | 0.470 / 0.727 | 0.432 / 0.578 | **0.429 / 0.550** |
| usual: raise / all-in raise | 0.880 / 0.356 | 0.788 / 0.360 | 0.819 / 0.420 | **0.738 / 0.289** |

Curve + fix predicts best in all eight groups; its folds to an all-in raise are 26% (real 21%)
and 15% (real 12%). Without the curve the fix helps against raises but not against all-in raises.

(Later: a match with the fix did not remove these losses, see "Result for the raise fix".)

**Does this explain the losing hands?** In the 94 turn and river hands of the losing group (`_v2` bots,
`F` raises, `L` does not) the curve expected 35% folds, the bots folded 19%, and the fixed read says 19%.
Those hands lost 13.6 bb each on average. When the bot folded, `F` came out 19 bb ahead of `L`, and 21 bb
behind when he did not, so 16 points of missing folds are worth about 6 bb, roughly half of the loss.
In the same group against the usual six the curve happened to be right (20% expected, 19% real)
and there was no clear loss (−2.4 bb each, 27 hands).

**What the fix does to the play is not settled.** Solving 15 of the losing spots again on a CPU
(from the preflop ranges, skipping the flop) the share of raises went from 36% to 32%, `L` 18%. That is
too few spots to call a change. Some raises go away, others appear, since a player who calls
raises more often is also worth raising for value.

**Not explained.** Against the usual six this group of hands cost only 1.2 bb/100, so the −16.8 there has another
cause or is luck (its interval includes 0). Most of it is tag (−65.8 ±47.2), in hands where a jam became
a smaller bet. Better prediction has failed to win before (size buckets, relative reads), so the fix needs
its own match.

## Old bots dropped (2026-12-24, NZ time)

Ruiqi: do not count the old bots any more, they are flawed. They hardly fold to a bet of any size (station
8% to four times the pot, `station_v2` 62%), and their preflop ranges stay those of a six-player
table when heads-up. From here on every check in this file uses the six `_v2` bots only. The `_v2` bots are
still rule bots, so a pass is not proof against people.

* Step 2 (fold curve) on the `_v2` bots alone: −0.9 ±29.4, still not adopted.
* The live reads settings (trust, early reads, preflop ranges) were all chosen on the old bots. A plain
  GTO arm on the `_v2` bots (`GV`, same decks as `LV`) is queued and shows whether live still beats GTO there.

## Check for the raise fix (decided before running)

* `R` = live settings + `--fold-curve --raise-reads` against the finished LV-s0 / LV-s10 (= `L`): six `_v2`
  bots, same deals and settings as step 2, seeds 0 and 10, 500 decks per bot, `--from-deck 25`.
* Adopt if the pooled paired R − L is > 0 with a 95% lower bound ≥ −20 bb/100 and nothing crashes.
  (A first version, never run, also asked for the usual six.)
* Also report R − F and the group "raises where `L` does not".
* Bias: the fix was found on these same deals and bots, so a narrow pass needs new seeds before it
  goes live.
* With intervals near ±29, the mean has to be about +9 or more to pass.

## Result for the raise fix (2026-12-24)

Run on Ruiqi's PC from b0ecd39, six `_v2` bots, paired by deck, `--from-deck 25`, seeds 0 and 10
(5,700 decks). `R` = live + `--fold-curve --raise-reads`, `L` = live, `F` = live + `--fold-curve`,
`G` = plain GTO.

| comparison | bb/100 | bootstrap 95% | seed 0 | seed 10 |
|---|---|---|---|---|
| **R − L (the rule)** | **−4.3 ±27.6** | −32.2 to +23.0 | +20.6 ±38.2 | −29.1 ±39.8 |
| R − F | −3.4 ±25.9 | −29.6 to +22.2 | +15.9 ±36.9 | −22.7 ±36.3 |
| L − G | +22.9 ±34.3 | −10.5 to +58.0 | +11.8 ±47.8 | +34.0 ±49.2 |
| R − G | +18.6 ±33.8 | −16.2 to +52.2 | +32.4 ±46.7 | +4.9 ±48.9 |

| bot | R − L | R − F | L − G |
|---|---|---|---|
| nit_v2 | −7.7 ±29.1 | −3.9 ±33.1 | +26.8 ±38.9 |
| tag_v2 | −19.8 ±64.3 | +10.9 ±51.4 | +53.7 ±64.8 |
| lag_v2 | +8.9 ±66.6 | +59.5 ±55.1 | +23.2 ±90.1 |
| station_v2 | −28.0 ±92.3 | −65.6 ±72.7 | +18.4 ±98.9 |
| maniac_v2 | −46.2 ±81.9 | −5.5 ±103.6 | +123.6 ±119.1 |
| passive_v2 | +67.0 ±52.0 | −15.9 ±36.7 | **−108.1 ±67.0** |

Hands with a postflop bet of 50 bb or more: G 406, L 1703, F 792, R 883.

**Health.** No crash or restart, 3 fallback decisions in 12,000 hands, GPU the whole time (flop 1.4 s,
turn 0.4 s, river 0.1 s per solve).

**Decision: not adopted.** The mean is not above 0 and the lower bound is below −20. `--fold-curve` and
`--raise-reads` stay in the code, default off; live is unchanged.

**The read is fixed, the play is not.** On the hands of `R`, folds predicted by the read `R` used and real folds:
facing a bet 30% / 32%, an all-in bet 73% / 75%, a raise 8% / 8%, an all-in raise 24% / 21%. The
group the fix was meant for did not improve: hands where `R` raises and `L` calls or folds
lose **−15.0 ±8.8 bb/100** (153 hands; it was −13.5 ±9.4 with `F`, on the same deals, so this is not
independent evidence). So the earlier explanation, too many folds expected against raises, does not
carry these losses. In 132 of the 153 hands the bot did not fold, and those lose 13.5 bb each. A guess that fits, not
checked: the lock matches how often a bot continues but keeps the solver's mix of hands, and a rule bot that has bet
continues with a stronger one.

**Live against plain GTO on the `_v2` bots.** Live is ahead by +22.9 ±34.3, which meets the usual rule
(mean > 0, lower bound ≥ −20) but is not clearly above 0. On the old bots the same lead was +203 ±39. Most
of the lead seen so far came from bots that hardly fold. Against passive_v2 live is clearly worse than GTO:
the largest single part is turn bets that live turns from about 3/4 pot into an overbet or a jam
(77 hands, −7.9 ±4.7 bb each).

## Check for step 1 (decided before running)

Rewritten on 2026-12-24 (NZ time) for the `_v2` bots, before any of these runs. The old version ran the usual
six bots; its runs (XO, LO, X1 in `experiments\fold-curve`) do not count, whether finished or not.

* Main: live settings + `--exact-size` against live settings, six `_v2` bots with
  `--bot-bet-sizes 0.08,0.15,0.25,1.5,2` (a random one of these for every postflop bet), same deals,
  500 decks per bot, seeds 0 and 10, all hands (XV − OV).
* Safety, only if the main check passes: the bots' own sizes (one fixed fraction each, 0.5 to 1.0),
  live settings + `--exact-size` against LV (XN − LV), all hands.
* Adopt if the main pooled paired mean is > 0 with a 95% lower bound ≥ -20 bb/100, the safety check's
  lower bound is ≥ -20 bb/100, and nothing crashes. Report seconds per decision.
* Runs after the raise fix, in the same tasks (`apai-raise-reads-s0` / `-s10`).

## Result for step 1 (2026-12-25)

Run on Ruiqi's PC from b0ecd39, six `_v2` bots with odd bet sizes, all 6,000 decks, seeds 0 and 10.
`XV` = live + `--exact-size`, `OV` = live.

| | bb/100 |
|---|---|
| **XV − OV (the rule)** | **−4.1 ±22.6** (bootstrap −26.7 to +18.5) |
| seed 0 / seed 10 | +5.8 ±31.9 / −14.0 ±32.1 |
| nit / tag / lag | −14.1 ±28.6 / +11.5 ±50.3 / −5.5 ±62.9 |
| station / maniac / passive | +7.6 ±58.9 / −34.1 ±79.4 / +10.2 ±36.9 |

**Decision: not adopted.** The mean is not above 0 and the lower bound is below −20. `--exact-size` stays in the code, default
off; live is unchanged. The safety run (XN) was not needed and did not start.

**Health.** No crash. Both OV runs were stopped once by the low-memory guard and went on from the last checkpoint; a
few hands of maniac were dealt again and the later deal counts. 1.6 s per decision instead of 1.5.

**It does what it was built for.** Our reply to the first odd bet, fold / call / raise in %:

| bet | turn, live | turn, exact | river, live | river, exact |
|---|---|---|---|---|
| 8% | 52 / 35 / 13 | 7 / 76 / 17 | 42 / 36 / 23 | 19 / 56 / 25 |
| 25% | 52 / 36 / 13 | 29 / 57 / 14 | 59 / 29 / 12 | 46 / 39 / 15 |
| 200% | 52 / 36 / 12 | 68 / 15 / 17 | 57 / 36 / 7 | 72 / 20 / 8 |

**Where the money went** (looked up afterwards, so only a hint; the reply to the odd bet differs, share of XV − OV):

| reply in OV → XV | hands | bb/100 |
|---|---|---|
| fold → call | 477 | +4.5 ±9.7 |
| call or raise → fold | 140 | +5.6 ±7.7 |
| raise → call, raise → other raise | 130 | +9.2 ±8.9 |
| call → raise | 107 | −6.9 ±7.9 |
| fold → raise | 28 | −6.1 ±4.8 |
| same reply, other play later in the hand | 177 | −7.8 ±9.6 |

The better folds and calls went the right way, the added raises lost, as in the raise-fix match. The `_v2` bots fold to 1 to 12%
of raises, people to about 40% (docs/phase11-human-bots.md), so this match punishes raises more than people would. The gain to expect is
small as well: about 3% of a pot of 15 bb in a quarter of the hands is some 10 bb/100, less than the ±22.6 of
this test. So the match shows no gain, but it cannot rule out a small one. A fair repeat would use the `_v3` bots.

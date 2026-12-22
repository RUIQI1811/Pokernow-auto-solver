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

**2. With today's flat reads: it runs to tiny bets** (same script, 16 rivers, trust 0.6).
A read says "folds X% to a bet" with no size, so the solver believes an 8% bet folds out as
many hands as a 75% one. It picked 8% (the smallest offered) in 59 of 64 cases.
"Really" scores the same strategy against a villain who folds in proportion to pot odds,
s / (1 + s). Gains over live, % of pot:

| hero, villain's fold to 75% | flat read believes | flat read, really | sized read, really | sized read, live menu |
|---|---|---|---|---|
| OOP, 25% | +5.3 | +7.2 | +11.1 | +2.3 |
| OOP, 50% | +14.8 | +8.5 | +14.4 | +5.7 |
| IP, 25% | +6.2 | +0.9 | +3.4 | +0.3 |
| IP, 50% | +18.1 | -1.0 | +12.8 | +12.3 |

* In position against the 50% folder nearly all of the gain (+12.3 of +12.8) comes from knowing
  how folds change with size, not from a free size. Against the 25% folder both are small.
* Out of position small leads do gain, but the villain here raises 5% at every size. If he
  raises small bets more often, as the solver does, that gain shrinks. Treat it as a
  hypothesis about passive opponents.
* The pot-odds curve is an assumption. Our rule bots fold less to big bets than that, which is
  why `--relative-reads` lost (docs/phase6-relative-reads.md). The curve has to be measured.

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

1. **Opponent's real size in the tree** (`--exact-size`, default off). On the turn and river,
   when the opponent's bet is far from every tree size, solve the street again with his real
   size added and answer from that. Flop: later, since the stored flop library has one size.
2. **Measure folds by size** from real hands and fit one curve per opponent (fold share as a
   function of bet size, pulled to a common curve when data is thin).
3. **Free sizes for our own bets**, river first: a few sizes, keep the best EV under the
   measured curve, never below a size we have data near. Only after step 2.
4. **When Brown's bot is released:** check license, hardware and stack depth, then use it as a
   strong heads-up sparring partner and as a check on our GTO baseline.

Not planned: training our own value network. The three-size tree tests already lost
(docs/phase6-multi-size-tree.md), and the published edge (1 to 2 bb/100) is far below what our
matches resolve (about ±15 to ±50 bb/100).

## Check for step 1 (decided before running)

* The six bots each bet one fixed fraction of the pot (0.5 to 1.0), so the usual match cannot show the gain. It is
  run only as a safety check: live settings + `--exact-size` against live settings, same deals,
  500 decks per bot, seeds 0 and 10, all hands.
* The gain is tested against the same six bots with their bet size changed to a random 8%, 15%,
  25%, 150% or 200% of the pot, both arms on the same deals.
* Adopt if, on the odd-size bots, the pooled paired mean is > 0 with a 95% lower bound
  ≥ -20 bb/100, the safety check's lower bound is ≥ -20 bb/100, and nothing crashes. Report
  seconds per decision.
* The run is on Ruiqi's PC and starts only when Ruiqi says so.

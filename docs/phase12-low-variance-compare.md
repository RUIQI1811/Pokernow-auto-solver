# Phase 12: a comparison with less luck in it

A match of 5,700 decks leaves ±24 to ±28 bb/100 of luck. Four changes in a row ended within 5 bb/100 of zero, so the
matches could not say whether any of them helps. More hands are the slow way out: half the interval costs four times the hands.

## Idea

We know exactly how the `_v3` bots play (`apai.agents.human_like`): for any hand they could hold, the chance of every
action can be calculated. So after a match, the saved hands can be scored again without most of the luck:

1. **The bot's cards.** Instead of the one hand it held, take all hands it could hold there, each weighted by how likely the
   bot would have played it this way, and average our result over them.
2. **The cards to come.** At every flop, turn and river card, take out the part of the result that came from this card
   being better or worse for us than the average card.
3. **The bot's choice.** At every action of the bot, take out the part that came from this action being better or worse
   for us than its average action. If we go all-in and the bot folds 60% of the time, we score 60% of the pot
   and 40% of the call, whatever it did this time.

Points 2 and 3 subtract a term whose average is exactly zero, whatever estimate of the situation's worth is used. A bad
estimate removes less luck but does not shift the result. (Known as AIVAT, Burch et al. 2018, and "imaginary observations",
Bowling et al. 2008.) The bot's hidden cards are used for scoring after the match only, never for a decision.

What stays: the luck in our own random choices, and which situations come up.

It works only against bots whose chances are known: `_v3`, not the rule-based `_v2` bots, not people.

## Check (decided before running)

On the finished runs `L3`, `G3`, `R3` of phase 11 (six `_v3` bots, seeds 0 and 10, `--from-deck 25`). In the cloud, no new hands.

* **The bot's chances are right:** for given situations they match how often the real bot code does each thing (unit test), and
  in every saved hand the bot's own action is possible with the hand it held.
* **No shift:** new score minus old score, averaged over the hands of each run, is 0 within its 95% interval, for each of the three.
* **Less luck:** the interval of the paired differences L3 − G3, R3 − L3 and R3 − G3 shrinks. Below 30% it is not worth using.
* **Same conclusion:** each new difference lies inside the old interval. It may decide more, because its own interval is narrower.
* If all four hold, new matches against `_v3` bots report both scores and the new one decides, with the same rule (mean > 0,
  lower bound ≥ −20). The decisions already made on `L3` and `R3` stay: their rule was set on the old score, and
  the new numbers are reported next to them.

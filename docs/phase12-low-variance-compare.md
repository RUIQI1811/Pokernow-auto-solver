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

## Result (2026-12-28)

`scripts/compare_less_luck.py` on the 34,200 hands of the three runs, about 20 minutes on 4 cloud cores.

| bb/100 | old score | new score | interval |
|---|---|---|---|
| **L3 − G3** (live − plain GTO) | +3.6 ±28.0 | **−1.4 ±12.5** | 55% narrower |
| **R3 − L3** (new read − live) | −3.7 ±23.7 | **−3.7 ±10.1** | 57% narrower |
| **R3 − G3** (new read − plain GTO) | −0.0 ±23.3 | **−5.1 ±11.5** | 51% narrower |

| new score by bot | L3 − G3 | R3 − L3 |
|---|---|---|
| nit / tag | +9.6 ±28.0 / −13.3 ±22.9 | −0.9 ±17.5 / −1.3 ±21.7 |
| lag / station | +28.6 ±32.2 / +9.5 ±32.0 | −10.3 ±25.9 / −3.2 ±27.5 |
| maniac / passive | −18.0 ±41.0 / −24.9 ±23.9 | −15.5 ±34.1 / +9.1 ±18.4 |

All four points of the check hold:

* **The bot's chances are right.** They match 1,200 draws of the real bot code in six situations (`tests/test_less_luck.py`), and
  no saved hand holds an action the bot could not have taken. (An early version was wrong where a fitted bluff share is above 1; the
  comparison with the bot code found it before any run was scored.)
* **No shift:** new minus old score is −1.3 ±32.7 (`L3`), +3.8 ±23.7 (`G3`), −1.3 ±27.7 (`R3`). These intervals are wide, since they
  carry the luck of the old score. The sharper proof is the test that an all-in scores exactly the same whether the bot folds,
  or calls and wins.
* **Less luck:** intervals 51% to 57% narrower, worth 4 to 5 times as many hands.
* **Same conclusion:** every new difference lies inside the old interval, and the rule (mean > 0, lower bound ≥ −20) is missed
  by `L3` − `G3` and `R3` − `L3` on both scores.

**What it adds.** Against people-like bots the reads of live are worth between −14 and +11 bb/100, so the +203 and +23 seen
on older bots do not carry over. They cost nothing we can see either: live stays. The plain win rates are
+11.3 ±14.8 for live, +12.8 ±12.9 for plain GTO, +7.7 ±14.2 for the new read.

**From now on** matches against `_v3` bots report both scores, and the new one decides. With 5,700 decks it sees
differences of about 12 bb/100 where the old one needed about 25.

## Where does live lose to plain GTO? (decided before looking)

`L3` − `G3` is about zero in total. That can hide situations where the reads cost money next to others where they win.

* Unit: one hand of `L3` minus the same hand of `G3`, new score. Only hands that were played differently count; a hand
  belongs to the situation at the **first different action**.
* Cuts, each on its own: (1) street and change (what GTO did → what live did; bets by size: under half the pot, half to a full pot,
  above, all-in); (2) street, our role and what we faced; (3) street and bot; (4) street and kind of preflop pot;
  (5) street and position; (6) street and how many hands the read rests on (50–199, 200–599, 600 and more).
* **Find on seed 0:** a situation with at least 40 hands whose mean is negative with |t| ≥ 1.96. Positive ones are listed the same way.
* **Confirm on seed 10:** same sign and one-sided p < 0.05 after Holm's correction over all candidates of that sign.
  Only confirmed situations are reported as findings. The number of situations looked at is reported too.
* Known beforehand: the old scores of both seeds were cut by (1) in phase 11, so seed 10 is not entirely unseen for that
  cut. Nothing was picked from it here.
* No confirmed situation means no change is proposed.

### Result (2026-12-28)

`compare_less_luck.py --scores`, then `scripts/diag_where.py`. The hands were played differently in 3,122 of 11,400 cases.

**No losing situation is confirmed, so no change is proposed.** 60 situations had 40 or more hands on seed 0. Numbers are
what a situation adds to the total, in bb/100:

| | candidates (seed 0) | seed 0 | seed 10 | corrected p |
|---|---|---|---|---|
| live loses | river, against station | −4.4 | −2.5 | 0.21 |
| | river, on the button | −8.4 | −3.6 | 0.24 |
| | river, caller, nothing to call | −3.6 | −2.9 | 0.24 |
| | river, single raised pot | −6.5 | −3.5 | 0.24 |
| **live wins** | **turn, in the big blind** | **+9.3** | **+11.0** | **0.016** |
| | turn, check → all-in bet | +4.8 | +1.4 | 0.68 |
| | turn, reads from 600 hands or more | +11.0 | +2.8 | 0.68 |
| | turn, against station | +8.0 | +1.6 | 0.68 |

* **Confirmed: the reads earn money on the turn in the big blind**, about 10 bb/100 of all hands.
* **A lead, not a finding: the river.** All four losing candidates are river situations and overlap. The whole river, a cut made
  after seeing this table, comes to −9.4 ±7.8 on seed 0 and −5.7 ±7.0 on seed 10 (both: −7.6 ±5.2). The turn is +8.9 ±9.2,
  the flop −2.7 ±6.4. So the reads may win on the turn and give it back on the river. These hands suggested the idea, so they
  cannot prove it.
* The test for it needs no new code: `--offset-streets flop,turn` (reads everywhere but on the river) against live, on **new seeds**.
  The most to expect is a few bb/100. Two new seeds would leave about ±5, so a gain of that size could still be missed.

## Test: the river without the read (decided before running, 2026-12-28)

Ruiqi chose to test the river lead on his PC. Question: does live do better on the river against the `_v3` bots when it plays
plain GTO there and keeps the reads on the flop and turn?

**Why not simply replay seeds 0 and 10 against the old `L3`.** The lead was picked because `L3` looked bad on the river on those
decks. Part of that is luck, and the same luck would sit in `L3` again: the new arm would look better than it is. So both arms are
played on **new decks** (seeds 20 and 30), and the old hands are not added to the result.

**How.** `gto_vs_bots.py --river-replays 6`. One match with the live settings supplies the hands. Each hand that reaches the river
with a read is taken back to the end of its turn and finished on 6 other river cards by two arms, from the same ranges and with
the same random numbers:

* `live`: the river with the read, as now;
* `gto`: the river without it, what `--offset-streets flop,turn` would play.

The match costs about as much as one arm, because the river is a tenth of its time, and six cards per hand average out much of the
luck. Known limits: the bot's hand stays the same in all replays (the new score averages over what it could hold); the reads are
those of the live arm in both (the bots never adapt, so the other arm's reads would differ only by chance); heads-up, 100 bb.

**Size.** Six `_v3` bots × 500 decks × seeds 20 and 30, counted from deck 25: 5,700 decks, 11,400 hands.

**Rule.** `gto` − `live`, new score, `compare_rivers.py --from-deck 25`, in bb/100 over all hands. One look, after both seeds are finished:

| 95% interval | meaning | what follows |
|---|---|---|
| all above 0 | the river read costs chips | ask Ruiqi to switch it off on the river |
| contains 0 | not shown | live stays, the lead is dropped, no further match on it |
| all below 0 | the river read earns chips | live stays |

This is stricter than the usual rule (mean > 0, lower bound ≥ −20), because the lead was picked from many cuts and nothing larger
than a few bb/100 is expected: the usual rule would pass almost any result. The seeds and the bots are reported one by one, but do
not decide. A crash that `--resume` cannot repair voids the test.

### Result (2026-12-29)

`T3-s20` and `T3-s30` at 329ce4d, both finished without a restart. 2,872 hands reached the river with a read and were replayed on
17,232 river cards; the two arms acted differently on 3,530 of them. `gto` − `live` in bb/100, a positive number means the river
is better **without** the read:

| | new score | chips won |
|---|---|---|
| **all** | **+2.6 ±2.7** | +3.7 ±5.5 |
| seed 20 / seed 30 | +2.0 ±3.9 / +3.2 ±3.8 | +2.4 ±7.4 / +4.9 ±8.1 |
| nit | +2.0 ±5.1 | −6.3 ±9.3 |
| tag | +0.9 ±5.5 | +3.1 ±12.0 |
| lag | −10.1 ±6.8 | +1.2 ±14.4 |
| station | +16.3 ±6.6 | +14.4 ±16.6 |
| maniac | +1.2 ±9.7 | +0.4 ±16.4 |
| passive | +5.1 ±5.2 | +9.1 ±10.0 |

**Decision: the interval contains 0 (−0.1 to +5.3), so by the rule live stays as it is and the river as a whole is dropped: no further
match on it.** It is a close call. If the river read costs anything overall, it is about 3 bb/100 and at most about 5, half of
what the old hands suggested (−7.6), as expected of a lead picked for looking bad.

* **By bot, which does not decide:** the total hides two opposite effects. Against station the read costs 16 bb/100, against lag it
  earns 10. Both hold after Holm's correction over the six bots (p < 0.001 and p = 0.02). "River, against station" was also one of the
  four losing candidates above, so this is its second sighting, on new decks. Why the read fails there is not known. The
  place to look is the read against players who call too much, not the river in general.
* **Health:** no crash, no fall back to the CPU, no solver error in the replays. The match itself used the rule fallback 11 times.
  Each seed took 11 hours beside other work on the PC, not the 7–8 planned (5–10 s per hand).

## Why does the river read fail against station? (hypothesis written before opening the replays)

Analysis of finished hands only. `scripts/diag_river_read.py` puts the read next to what the bot really does (its exact chances over
the hands it could hold). On the **old** hands (`L3`, seeds 0 and 10) station faces a river bet of over 2 pots 79 times: the read
says he folds 40%, he really folds 81%. In 70 of the 79 the river cell had fewer than 20 chances, so the read was borrowed from his flop and
turn play, where bets are small. Against bets of 0.7–1.1 pot the gap is small (48% against 55%), and how often he bets himself is read well
(38% against 34%).

**Hypothesis:** live believes that station calls river jams far too often. So it jams hands for value that are not good enough, and gives up
bluffs that would work.

**What has to be seen on the new replays (seeds 20 and 30), opened only after this was written:**

1. Facing river bets of over 2 pots the read's fold share is again at least 20 points below the real one.
2. The loss sits where live jams or bets over 2 pots and GTO does something else, or where GTO does so and live does not: these partings
   together lose with a 95% interval below 0, and they make up at least half of the 16 bb/100.
3. The loss is mainly in hands with a borrowed read.

1 and 2 together: the cause is likely. 1 without 2: the read is wrong there, but that is not where the chips go. Known weakness: the read
misses jams by as much against the other five bots (lag 49% against 75%, passive 49% against 93%), and there the river read does not lose
clearly. So the gap alone does not explain why it is station.

### Result (2026-12-29)

`diag_river_read.py --replays` on `T3-s20` and `T3-s30`. Costs are `live` − `gto` in bb/100, new score, 95% interval over decks.
Station's total comes out as before (−16.3 ±6.6), and all three predictions held:

1. **The read is wrong about jams.** Facing over 2 pots it says that station folds 40%; he folds 84%.
2. **The loss is in the jams.** Hands in which only one arm puts in a jam (all-in or over 2 pots): −14.8 ±6.1 of the 16.3.
3. **It comes with borrowed reads:** −15.6 ±6.2. His own river cell had enough chances in 2 of 83 cases.

One half of the hypothesis was wrong: live does not lose by giving up bluffs. The bluff jams that only GTO makes cost GTO 3.3 ±1.6 against station.

**It is not only station.** By how many of all hands ours beats on that river (this cut was made after seeing the table above):

| only one arm jams | station | other five together | all six |
|---|---|---|---|
| live, hand beats under 80% | −18.8 | −7.2 | **−9.1 ±1.5** |
| live, 80–90% | −3.7 | −1.7 | **−2.0 ±0.7** |
| live, over 90% | +4.1 | +4.7 | **+4.6 ±1.1** |
| GTO, under 80% (bluffs) | +4.4 | +5.3 | **+5.1 ±1.3** |

The read overstates calls to jams against all six bots by 28 to 44 points. Against the other five, good jams and skipped bluffs pay for
the thin ones. Station gets 204 of the 663 jams with hands under 80%, so there the bill is too large. That is why the river total looked like "about zero".

**How sure.** That thin river jams lose the chips is as good as certain: both seeds agree, five of the six bots show it (against tag it is
unclear), and the old decks (seeds 0 and 10, not used for this cut) say the same: −8.0 ±2.9 and −1.4 ±1.2 for the first two rows. That the read
causes them is very likely, not proven: nothing here re-solved the same river with a right read. One more sign: the size-aware read `R3`, which
jams far less, did better than live on station's old rivers (+17, t = 2.3), but its match as a whole was not better.

**Is it worth fixing? Yes.** A guard can be valued with the hands already played, because both continuations exist: *on the river, when the
read wants a jam that GTO does not play and the hand beats fewer than 90% of all hands, play GTO's action.*

| guard − live, all six bots | bb/100 |
|---|---|
| seed 20 / seed 30 | +10.8 ±2.4 / +11.6 ±2.5 |
| both | **+11.2 ±1.7** |
| old decks (seeds 0 and 10) | +9.4 ±3.1 |

It keeps the good part of the river read: guard − GTO is +8.6 ±2.1. The limit is not delicate: 80% to 95% all give +8 to +12.
Limits of this number: it is against the `_v3` bots, heads-up, 100 bb; the limit of 90% was picked on seeds 20 and 30 (the old decks were
only used to check it); and at this point the guard did not exist in the code. No live change follows from this section. The next step would be
to build it behind a switch, with its rule written first, and to play it on new decks.

## Test: the jam guard (decided before running, 2026-12-29)

**The switch.** `--river-jam-guard 0.9` in `gto_vs_bots.py` and `live_server.py`, off by default (`OffsetGtoAgent.river_jam_guard`),
heads-up only. When the river read wants to go all-in or put in two pots or more, with a hand that beats less than 90% of all hands, the
river is solved again without the read and played from there. GTO may still jam. Jams with better hands, smaller bets, folds and calls keep
the read. Off, nothing is computed and no random number is used, so live plays exactly as before.

**Question.** Does the guard earn chips on decks that had no part in finding it? The estimate of +11.2 ±1.7 comes from the hands that
also gave the limit of 90%, so it is probably too high.

**How.** As in the river test above: a live match supplies the turns and each river is finished on 6 other cards, now by three arms from the
same ranges and random numbers: `live` (no guard, as today), `gto` (no river read) and `guard` (live with the guard at 90%). The guard
acts on the last street only, so the replays contain its whole effect.

**Size.** Six `_v3` bots × 500 decks on new decks, counted from deck 25: 2,850 decks, 5,700 hands. That is half the river test. One seed of that
test gave ±2.4 to ±2.5 for the guard, so a gain of 5 bb/100 would be seen. Two tasks run side by side
(`scripts/pc/run_jam_guard.py`): `s40` plays nit, tag and lag (deck seeds 40–42), `s43` plays station, maniac and passive (43–45). Estimated 6 hours,
from the 11 hours that six bots took per seed. Before that a smoke run of 100 decks against maniac (`s992`), which is not scored. (A first one of 20 decks, `s991`, ran without errors, but
only 6 of its 54 replayed rivers had a river read, and the guard never had to act.)

```
python scripts/compare_rivers.py --from-deck 25 --pairs guard-live,guard-gto,gto-live s40=jam-guard/J3-s40 s43=jam-guard/J3-s43
```

**Rule.** `guard` − `live`, all six bots, new score, in bb/100 over all hands. One look, after both tasks are finished:

| 95% interval | what follows |
|---|---|
| all above 0 | ask Ruiqi to switch the guard on in live |
| contains 0 | the guard stays off, no second match to rescue it |
| all below 0 | the guard stays off |

Stricter than the usual rule (mean > 0, lower bound ≥ −20) for the reason given for the river test. `guard` − `gto`, the single bots and the chips won
are reported and do not decide. The limit is not tuned on these decks. A crash that `--resume` cannot repair voids the test, and so does a
solver error in more than 1% of the guard's re-solves (`river_jam_guard_errors`), because it then plays as live.

**What a pass would not show.** The bots are `_v3`, heads-up, 100 bb. People may call river jams more or less often than these bots; nothing here
measures that.

### Result (2026-12-30)

`J3-s40` and `J3-s43` at a56efbd, both finished without a restart. 1,467 hands reached the river with a read and were replayed on 8,802 river
cards. The guard solved the river again 691 times and changed the play in 470 of them. In bb/100, a positive number means the first arm
is better:

| | guard − live | chips won | guard − gto |
|---|---|---|---|
| **all** | **+11.9 ±2.8** | +10.3 ±5.7 | +7.0 ±3.2 |
| nit | +7.1 ±6.9 | +6.4 ±9.0 | +0.6 ±4.1 |
| tag | +8.1 ±5.2 | +2.4 ±12.0 | +2.1 ±3.4 |
| lag | +12.3 ±6.0 | +6.2 ±12.1 | +11.5 ±9.2 |
| station | +15.8 ±7.5 | +18.3 ±16.9 | +10.0 ±6.8 |
| maniac | +24.1 ±10.5 | +26.6 ±21.2 | +15.6 ±12.7 |
| passive | +4.2 ±3.5 | +1.8 ±8.7 | +2.4 ±7.4 |

**Decision: the whole interval (+9.1 to +14.7) lies above 0, so the guard passes. Ruiqi chose to switch it on in live on 2026-12-30
(`live_server.py --river-jam-guard` is now 0.9 by default; `0` = before).** The gain is as large as the estimate from the old hands (+11.2 ±1.7), so picking the limit on those hands did not flatter it.

* **By bot, which does not decide:** the guard gains against all six, each interval above 0.
* **Against plain GTO on the river:** the read with the guard is better than no read (+7.0 ±3.2). Without the guard it was not
  (`gto` − `live` +4.9 ±4.2 here, +2.6 ±2.7 before). The river read is worth keeping, but only with the guard.
* **Health:** no crash, no solver error in the replays, none in the guard's 691 re-solves. The tasks took 3.2 and 3.6 hours instead of the 6 estimated.
* **Limits:** `_v3` bots, heads-up, 100 bb. Whether people call river jams as these bots do is not measured.

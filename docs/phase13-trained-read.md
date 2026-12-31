# Phase 13: a read trained on people

Ruiqi, 2026-12-30, after hearing how the read works and what is wrong with it: "这些毛病都得改啊 你甚至可以完全重新设计一下".
This replaces the counted read by a trained one. It is off by default (`gto_vs_bots.py --agent trained`); live is unchanged.

## What was wrong

The read of `offset_gto.py` counts how often the opponent folds, calls and raises per street and role, and locks the solver to
these shares.

| Flaw | What happened |
| --- | --- |
| It ignores the size of the bet | he "folds 50%" to a quarter pot and to a jam |
| A street with few hands borrows from the other streets | the river was played on flop and turn counts |
| It is not trained and starts from nothing | no read for 50 hands, then a rough one |
| It changes how often he acts, not with what | his range stays the solver's |

Four earlier repairs (sizes in buckets, shares relative to GTO, a fold curve, raises apart) each fixed one of these and won nothing.

**Is there anything to win?** Checked first, on 1,080 finished rivers against the six `_v3` bots. Someone who knew the
bot exactly would win **103 ±12 bb/100** more than plain GTO on the river alone, 89 to 114 for every bot. The counted read won −4 there. So
the room is large, and the read was the problem.

## The new read

A small network (128 wide, 115 KB, numpy only at run time) answers one question: *what does this person do with this hand here?*
It gives the chance of nine actions: fold, check or call, six bet sizes, all-in.

* **The hand:** how many hands it beats now, how much that can still change, and its preflop looks.
* **The situation:** street, position, size of the bet faced, stack left, who bet on the earlier streets, the board.
* **The person:** 12 numbers. Zero is the average person.

How it answers the four flaws:

* **Size** is an input, for the bet he faces and for the bets he makes.
* **Streets** share one network, but the street is an input too. The river is learned from rivers.
* **Trained on people:** 1.1 million hands of about 5,400 people (public heads-up hands of 2009, the data of
  docs/phase11-human-bots.md). So it starts as the average person at hand 0. Every 25 hands (later 50) his 12 numbers move to what
  explains his own hands best, as far as his hands outweigh how much people differ.
* **With what:** what he did so far with each hand is his range, and the solver gets both: his range, and a lock *per hand* at every
  decision of his on the street.

Hidden cards stay hidden. In training and in play the read sees what an opponent sees: when he does not show, his actions are averaged over
the hands he could have held (`could_hold`), and if he mucks at a showdown, over those that lose to the hand shown.

**Safety.** `--trust 0.75`: he plays the read with probability 0.75 and the best answer to us otherwise (GTOpen's trust dial), and his range is mixed in
the same way with the solver's.

One thing the hands cannot teach: folded cards are never shown. Against huge bets, which people fold 82 to 91% of the time, "strong hands fold too" explained the folds
as well as "he had nothing strong" did, and the second version believed that hands beating 90% of all hands fold 43 to 64% to an all-in of more than four pots.
Training now charges for folding such hands (`STRONG` in `scripts/train_read.py`). It foretells unseen hands no worse for it.

## Checks before the match

**On people it has never seen** (135 players of three sites, none in the training data, 108,412 decisions after the flop). Log loss of the
next action (fold, check or call, bet or raise), lower is better, every read built from the hands before:

| | counted read (live) | trained read, average person | trained read, fitted |
| --- | --- | --- | --- |
| all | 0.668 | 0.644 | **0.623** (0.045 ±0.004 better than live) |
| river, facing a bet | 0.914 | 0.832 | 0.827 |

How often they fold to a bet of this size:

| Bet | people did | counted read said | trained read said |
| --- | --- | --- | --- |
| up to 0.4 pot | 28% | 47% | 28% |
| 0.4 to 0.85 pot | 48% | 47% | 46% |
| 0.85 to 1.3 pots | 60% | 50% | 60% |
| over 1.3 pots | 77% | 55% | 77% |

Moving toward the person helps before the flop from 25 hands on and after the flop from 50 hands on (`train_read.py check`, 105 people).

**On rivers, whole agent with its solver.** 360 finished rivers of phase 12 against the six `_v3` bots, both ranges the same for every agent, the result
calculated exactly from the bots' chances. bb/100 of all hands, more than plain GTO:

| | nit | tag | lag | station | maniac | passive | all six |
| --- | --- | --- | --- | --- | --- | --- | --- |
| live, with the jam guard | −5 | −3 | +14 | +7 | +48 | −10 | +8.4 ±7.5 |
| trained read, trust 0.5 | +7 | +7 | +4 | +8 | +5 | +16 | +8.0 ±7.3 |
| trained read, trust 0.75 | +13 | +12 | +9 | +16 | +12 | +33 | **+15.8 ±10.3** |

* Trained minus live is +7.4 ±12.2: these rivers cannot say which is better. That is what the match is for.
* Most of the gain comes from knowing people in general: at trust 0.75 the average person gives +14.4 ±9.8.
* Believed fully, with no safety margin, the read is worth about nothing against GTO (−6 ±20 fitted, +11 ±17 average, 144 other rivers). A best answer
  finds the read's mistakes, so the margin is needed.
* The room above is still large: true range and true answers win 96 on those rivers, his range from the read with his true answers 85. **The range is
  good now, the answers hand by hand are what is left to improve.**

These rivers and people were also used to build the read (two earlier versions, the choice of trust), so the numbers may flatter it a little.

## Match (decided before running)

Heads-up at 100bb against the six `_v3` bots, both arms on the same decks (seeds 50 to 55 and 60 to 65, never used before).

```bash
C="--decks 500 --hand-seeds --save-hands --checkpoint 25 --opponents nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3 \
  --flop-iters 60 --turn-iters 200 --river-iters 300 --flop-library <flop_library> --out-dir experiments/trained-read"
# A: live as it is since 2026-12-30, with the river jam guard
python scripts/gto_vs_bots.py $C --seed 50 --tag A-s50 --agent offset --trust 0.3 --refresh 200 --later-cards 0 \
  --offset-streets flop,turn,river --offset-base-iters flop=20 --offset-resolve-iters flop=30 --first-read 50 \
  --trust-ramp 200 --trust-max 0.6 --trust-max-hands 1000 --pf-reads --pf-reads-aggr 0.65,0.75 --river-jam-guard 0.9
# B: the trained read
python scripts/gto_vs_bots.py $C --seed 50 --tag B-s50 --agent trained --trust 0.75
# and the same two with --seed 60, tags A-s60 and B-s60
```

Ruiqi approved the run on 2026-12-30. It runs on Ruiqi's PC as the tasks `apai-trained-read-s50` and `-s60` (`scripts/pc/run_trained_read.py`), side by side.

* **Score:** `compare_less_luck.py --from-deck 25`, B − A, all twelve matches pooled. `compare_runs.py` is reported next to it.
* **B may go live if** the mean of B − A is above 0, the lower end of its 95% interval is at least −20 bb/100, and nothing crashed. Then
  Ruiqi is asked. Otherwise live stays as it is.
* **Also reported, does not decide:** each bot, the first 50 hands (where only B has a read), seconds per hand, solver errors.
* `--trust 0.75` was picked on rivers of the finished matches (table above), before this match, and is not tuned again on it.

**Known weak spot of this test.** The `_v3` bots were fitted to the same kind of 2009 hands that trained the read (docs/phase11-human-bots.md). A
win here says the read works on opponents like these. It does not show the same gain against people of today. The people it was
checked on above were never part of the training, but they are of the same time and sites.

## Result (2026-12-31)

12,000 hands per arm on Ruiqi's PC, both seeds finished without a crash or a retry. bb/100, trained minus live, from the 50th hand on (5,700 decks), 95% intervals:

| | luck removed (decides) | chips won |
| --- | --- | --- |
| **all** | **+16.9 ±12.6** | +31.5 ±28.7 |
| seed 50 | +8.5 ±17.3 | +39.8 ±40.4 |
| seed 60 | +25.3 ±18.3 | +23.2 ±40.8 |
| nit | +19.1 ±23.4 | +7.8 ±48.8 |
| tag | +33.9 ±24.8 | +24.7 ±64.3 |
| lag | +15.1 ±34.0 | −2.7 ±70.0 |
| station | −7.3 ±34.1 | −4.0 ±82.4 |
| maniac | +1.9 ±38.7 | +82.3 ±87.3 |
| passive | +38.8 ±27.6 | +80.6 ±62.1 |

Against the bots, live won 37.3 ±15.2 and the trained read 54.2 ±13.9 (luck removed).

**Decision: the rule is met** (mean above 0, lower end +4.3, no crash). Ruiqi chose to use it live on 2026-12-31.

* **First 50 hands** (does not decide): +10.3 ±34.3, which says nothing either way.
* **Big pots are rarer.** It puts 50 big blinds or more into a postflop bet in 338 hands, live in 947. Chips won in those hands: 6,869 against 9,273.
* **Speed.** With two matches side by side 5.0 seconds per hand against 3.7. All of the difference is the flop (6.5 against 4.6 seconds per solve). Alone on the
  GPU a flop took 5.0 against 2.6 seconds (80 hands, station).
* **Health.** No solver errors and no fall back from the read to plain GTO. The simple rule took over in 21 of 30,225 decisions, for live in 19 of 31,378.
* **Deep stacks.** The match was played at 100bb. On the 135 unseen people the read foretells as much better than live's at 120 to 400bb (log loss
  +0.043 ±0.005, 42,315 decisions) as at 80 to 120bb (+0.046 ±0.005). That is about the prediction, not about chips.

## Live switch

On by default since 2026-12-31. `live_server.py --trained-read 0` goes back to the counted read. It plays heads-up when the smaller stack starts the hand with 40 to 400 big blinds. All other hands, and tables of three
or more, keep the counted read, which goes on counting in the background. Both reads of an opponent are saved in the same file, so switching back loses nothing.

Trial on Ruiqi's PC with the live settings (`scripts/try_live.py`, 150 hands at 100, 200, 400 and 500bb): no errors, no fallback. A flop suggestion took
2.4 to 4.1 seconds on average and 6.0 at most, the turn at most 1.5. At 500bb it went back to the counted read, as intended.

**A new opponent gets plain GTO (Ruiqi, 2026-12-31).** Ruiqi does not want the play against an unknown player to come from the people the read was trained on. So
live plays plain GTO for the first 25 hands, and the trust then climbs evenly from 9% to the full 75% at 200 hands (`--trained-ramp 200`; 0 is the version that
played the match, with full trust from the first hand). This ramp has not played a match. It cannot be far from what was measured: at trust 0 it is GTO, at 200 hands it is arm B.

Matches against live from now on: at 100bb the control arm is B of the match above plus `--trust-ramp 200`.

## Limits

* Heads-up only. Tables of three or more keep the counted read.
* Stacks of 40 to 400 big blinds. Deeper ones are guesses.
* The people of 2009 set the starting point. Against someone very different it takes his hands to correct it: after 100 hands most of the
  preflop difference is in, and after the flop less, because those hands are rarer.

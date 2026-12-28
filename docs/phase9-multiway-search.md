# Phase 9: multiway flops, solved the way Pluribus did

Ruiqi asked on 2026-12-22 what Libratus and Pluribus offer us, and chose "plan and prototype
first" for multiway pots. **The live server uses it since 2026-12-27
(`--no-multiway-search`: the old rule); in the agents it is off unless asked for.** On the PC, against bots
trained on human hands, it beat the rule by +2.54 ± 0.98 bb per multiway hand with reads from 500 hands, by +1.29 ± 0.88 with
reads from 100, and by +1.08 ± 0.90 without any. The sections below are in the order they were written.

## Today

Before this phase, when three or more players saw the flop, `RingGtoAgent` / `RingOffsetGtoAgent` did not solve.
A rule compares our share of the pot with fixed thresholds against the *preflop* ranges, never
bluffs, and keeps doing so after the pot comes down to two players. Among the bots 15-25% of
flops are 3-way and 1-3% have four or more players (docs/phase7-six-max.md).

## What Pluribus did, and what we take

Sources: depth-limited solving paper ([arXiv 1805.08195](https://arxiv.org/abs/1805.08195),
method and experiment sections read) and the
[Pluribus supplement](https://noambrown.com/papers/19-Science-Superhuman_Supp.pdf) (read
through a web summary only: the site is blocked from the cloud container).

| Pluribus | Here |
| --- | --- |
| 3+ players on the flop: solve to the turn or to just after the second raise, whichever comes first. Turn and river: solve to the end | Flop and turn: solve to the end of the street, one raise after the first bet. River: to the end |
| At that point every player picks, per hand, one of 4 ways to play on: baseline, or baseline with fold / call / raise probabilities × 5 | Same four |
| The baseline is a strategy trained offline by self-play (the "blueprint") | We have none for multiway. A fixed rule stands in: one more betting round (3/4 pot) at the strength each hand has on the final board |
| Re-solve from the start of the street, with every combo | Same |
| An opponent size that is not in the tree is added and the street solved again | Same for the first bet of a street; raises go to the nearest size |
| Own earlier actions on the street stay frozen when it re-solves | Not done |

Neither has a guarantee to reach an equilibrium with three players.

GTOpen (pinned) has its own 3-way solver (`/api/mw/*`, beta) that solves to the river. Its
smallest useful flop tree (33/75% bets, one raise, one 3/4-pot bet on turn and river) needs
**15.5 GB** compressed for wide ranges, about all of the PC card's memory, so the flop needs a
depth limit. Its turn (about 13.8 M entries) and river trees are small; on the PC's GPU they may be fast
enough to replace our solve there, which would also be closer to Pluribus.

## Prototype

* `apai.solvers.multiway.MultiwaySolve`: the street solver (numpy, CPU only, linear CFR with
  regret matching+). Bets 33% and 75% pot, raise pot, all-in when stacks are at most 1.5 pots.
* `RingGtoAgent(multiway_search=True)` and `RingOffsetGtoAgent(multiway_search=True)`: solve
  each street at our first decision; opponents' ranges narrow with what they do; when two
  players are left at the start of a street, the usual heads-up solves (with the read on that
  opponent) take over. The old rule answers where the search has nothing: 4+ players, a second
  raise, a player already all-in. Counters `mw_*`.
* Everybody is assumed to act at random 5% of the time, so answers to bets the solution never
  makes are trained too; actions below 15% of the mix are not played.
* `scripts/ring_vs_bots.py --multiway-search` (match flag), `scripts/multiway_ab.py` (cheap
  paired check on multiway hands only), `scripts/probe_multiway_search.py` (speed, and distance
  from GTOpen's full 3-way solve).

Known gaps: everyone is given the shortest stack (no side pots); preflop is unchanged.

## Checks in the cloud (CPU, 2026-12-22/23)

**Does the solver solve the right game?** River, same tree in both (148 nodes), GTOpen to a
0.19% gap. At the six decisions compared, 1000 iterations differ from GTOpen in 8% of the play,
200 iterations (default) in 11%, much of it hands close to indifferent. Overall action
frequencies are within 7 points at the first decision and 4 points at the others (1000
iterations).

**How good is stopping at the end of the street?** Two turns (Qs8h3d5c, Kh7h6d2c), typical
ranges of three callers, GTOpen solved to the river (gaps 0.5% and 0.8%; 343 s on 3 CPU
threads for the first). Share of the play that differs, mean of six decisions, 800 iterations,
2 seeds each:

| Rest of the hand | Qs8h3d5c | Kh7h6d2c |
| --- | --- | --- |
| four styles (Pluribus) | 17.1% | 15.3% |
| baseline only | 18.7% | 17.9% |
| checked down | 17.5% | 15.6% |

* Overall frequencies come out close: on Qs8h3d5c the first player checks 74% (full solve 76%),
  the last player after two checks 57% (61%).
* The four styles come a little closer than a single baseline, but simply checking the hand
  down does as well. So
  the stand-in baseline adds little; a better one is the likely way to improve the values.
* The old rule, same measure on Qs8h3d5c: 26-44% where it may bet (search 13-24%), 10-23% where
  it faces a bet (search 14-26%). The search is closer to equilibrium when betting, not when
  answering a bet.

**Speed.** 200 iterations on one cloud core, wide ranges (limped into, up to 1100 combos):
flop 5-7 s, turn about 5 s, river about 3 s. More numpy threads do not help. Four players take
about four times as long as three, hence the rule there. **Not measured on the PC.**

**Small match, rule against search** (`scripts/multiway_ab.py`: no reads in either arm, 4-handed
100bb, same cards and random numbers, only hands with a multiway decision, 150 iterations;
`ring4-100bb` solved in the cloud to a 0.023 bb gap):

| Table | multiway hands | search − rule, bb per multiway hand |
| --- | --- | --- |
| station, passive, LAG, seed 100 | 110 | −8.3 ± 6.5 |
| station, passive, LAG, seed 200 | 97 | −7.4 ± 9.9 |
| TAG, station, maniac, seed 100 | 134 | −1.8 ± 6.9 |
| TAG, station, maniac, seed 200 | 130 | +0.7 ± 6.2 |
| all | 471 | **−3.8 ± 3.6** |

**The search loses to the rule against these bots.** An earlier run (396 hands, other seeds)
lost by 4.8 ± 3.7; it exposed two faults, both fixed before the run above: the answer to a bet
that nobody makes in the solution was never trained (it folded a set to a jam), and leftover
noise actions were played.

Where it goes, by the first action that differs: betting a smaller size than the rule (−929 bb
over 24 hands), raising where the rule calls (−686 over 14), checking where the rule bets
(−585 over 23); betting where the rule checks gains 402 over 28. The likely reason, not
proven: these bots call far too much, the rule simply bets big for value and never bluffs, and
the search plays as if they folded correctly. It is the same lesson as the heads-up tests.
This says little about people, who do fold.

## Reads in multiway pots (step 1 of the next steps)

`RingOffsetGtoAgent(multiway_search=True)` now uses each opponent's read (public actions only) in
three places; `multiway_reads=False` turns it off. Heads-up pots are unchanged.

* **Preflop range**: his own preflop read along the hand's line, as in heads-up flops.
* **This street**: at every decision he is held to the read with probability *trust* (the
  heads-up dial: 0.3 at 200 hands up to 0.6 at 1000) and is free otherwise. Held means: his fold /
  passive / aggressive shares are the read's, and the hands that lose least value by it are the
  ones that change. Everyone else, we included, answers that mix.
* **Rest of the hand**: with the same probability he bets and calls with his best hands, as often
  as his read for the next street says; otherwise he picks among Pluribus' four styles.

Checks: in a solve the held shares come out as asked (median error 0.1-0.2 points, worst 2.4).
Against two "calls 80%" players our bluffs with weak hands largely disappear and the 3/4-pot bet
grows; against two "folds 75%" players we bet small with nearly everything. Reads add about 20%
to the solve time.

**Rule, written before the run (2026-12-23).** `scripts/multiway_ab.py --reads 500`: the same two
tables, fresh seeds 300 and 400, 150 iterations, 80 minutes per process, three arms on the same
cards: the rule, the search without reads, the search with reads. Reads come from 500 hands the
rule played beforehand and then stay fixed (trust 0.41). Pooled over the four files, *reads − rule*
decides:

* mean ≤ 0: stop here, the rule stays.
* mean > 0: go on to the PC steps below (after asking Ruiqi). It counts as a win only if the 95%
  interval is above zero; otherwise it is reported as unclear.

Only seeds 0 and 7 were used while writing the code. A caveat that cannot be removed cheaply: once
a multiway pot comes down to two players, the reads arm also uses the read in the heads-up solve,
while the rule plays on as today. That is what live would do.

### Result (2026-12-23, seeds 300 and 400, 658 multiway hands, 1679 decks)

bb per multiway hand, 95% error over decks:

| Table | hands | search − rule | reads − rule | reads − search |
| --- | --- | --- | --- | --- |
| station, passive, LAG | 303 | −2.2 ± 4.5 | +5.8 ± 5.2 | +8.0 ± 5.2 |
| TAG, station, maniac | 355 | −1.6 ± 4.0 | +1.3 ± 3.8 | +2.9 ± 3.6 |
| all | 658 | −1.9 ± 3.0 | **+3.3 ± 3.1** | +5.2 ± 3.1 |

**By the rule above this is a win, but a narrow one**: the interval runs from +0.2 to +6.5
(resampling whole decks gives +0.3 to +6.5). Per file, reads − rule is +8.8, +2.6, −0.1 and +2.8.
Nearly all of the gain is on the loose table; on the other one it is not distinguishable from zero.
No crash. The heads-up solve with a read took over in 66 of the hands; how much of the gain comes
from those was not separated. Solves took 7.1 s on average with reads and 6.4 s without, on a
cloud core with all four cores busy.

## Decision

Keep the rule live for now. The search with reads has earned the PC steps below. The search
without reads is dropped: it lost or was level in both cloud runs.

## On the PC (approved by Ruiqi 2026-12-23; written before the run)

One scheduled task, `apai-multiway`, that waits until both running phase-8 tests are finished
(`# ALL_DONE` in their logs) and then does the two steps by itself. Nothing live changes.

1. **Speed**: `probe_multiway_search.py --preflop ring6-100bb --boards 5 --no-ref`. Go on only if
   every one of the 15 solves (5 flops, turns and rivers, wide ranges, 200 iterations) takes at
   most 5 s; otherwise stop and report. Then, for information only, the turn and river again with GTOpen's full 3-way
   solve on the GPU (at most 20 minutes): if it takes ≤ 3 s it could replace ours there later.
2. **Match** against the live version, both arms at the same time, 500 decks per lineup (mixed,
   soft, hard), seed 0, `--save-hands`: L6 = `--hero offset`, M6 = `--hero offset
   --multiway-search`. **Opponents: the v2 bots** (`tag_v2` and so on, same lineups; now the
   default of `ring_vs_bots.py`). Compared with `compare_ring.py L6.json M6.json` over all decks. Usual rule:
   pooled paired mean > 0, 95% lower bound ≥ −20 bb/100, mean decision ≤ 10 s, no crash. Also
   reported: per lineup, slowest decision, share of decisions over 10 s, fallbacks.

Changed on 2026-12-23, before any of it ran: the plan first had the original bots. Ruiqi pointed
out that those are flawed (they hardly fold to bets, whatever the size) and suggested leaving them
out. At six seats the v2 bots play the same preflop, so the number of multiway pots stays the
same; after the flop they need 1.3 to 1.7 times better odds to call. **The cloud matches above
were played against the original bots**, so their result may not carry over.

### Speed test, first try (2026-12-23, 13:15 PC time): failed, no match played

| Street | seconds per solve | worst |
| --- | --- | --- |
| flop | 5.8, 5.7, 4.6, 3.7, 4.0 | **5.8** |
| turn | 4.1, 3.3, 3.3, 3.5, 3.6 | 4.1 |
| river | 2.9, 2.8, 2.8, 2.7, 2.7 | 2.9 |

Two of 15 solves were over 5 s, so the task stopped as planned. Another project was training on the
same PC at the time (about half of the CPU), which may have slowed it; not checked.

The solver was then made faster without changing the method: hands are ranked by the evaluator's C
function directly and the inner sums do less work. In the cloud, old against new, back to back:
flop 6.3 s to 3.1 s, flop with reads 7.6 s to 4.2 s, river 2.9 s to 2.0 s. The flop and turn
strategies are the same to five decimals. On the river 0.4-1.1% of the play differs, as much as from rounding
alone (moving the range weights by one millionth changes 1.5%). The 5 s limit stays.

### Speed test, second try (2026-12-23, about 23:25 PC time, 73d6d70): passed

Ruiqi's choice: test again, and play the match after everything already queued. Run once:

| Street | seconds per solve | worst |
| --- | --- | --- |
| flop | 2.7, 2.2, 2.4, 2.5, 2.6 | 2.7 |
| turn | 2.5, 2.7, 2.4, 2.8, 2.7 | **2.8** |
| river | 2.7, 2.6, 2.0, 2.3, 2.4 | 2.7 |

Two heads-up matches and another project were running on the PC at the time. The probe solves without reads;
reads add about a third to a flop in the cloud, and the match's own 10 s limit covers that. The match
(L6 against M6, as planned above) waits for the runs already on the PC.

### New opponents (2026-12-24, no match played yet)

Ruiqi: use the newest bots, and start with v3, which first has to learn multiway pots. v3 is trained on
human hands and so far only knows heads-up play. The match against the v2 bots above comes off the
queue; the same two arms and the same rule will be used against v3, with the lineups written here
before that run.

**State of v3** (2026-12-24): six styles that play at 3-9 seats, commit 891cf63 of PR #16
(docs/phase11-human-bots.md there). On hands from two poker rooms that the fit never saw, their folds to
bets in multiway pots are within a few points of people's; the v2 bots fold 11-39 points too little.
That commit merges into this branch without conflicts. All arms use its `human_v3.json` unchanged.

The three-player value network (PR #20) was to be a third arm if it passed its own check. It did not
(1.19% of the pot against a bar of 1.0%), so the match is the search with reads against the current rule.

### Match on the v3 bots (written beforehand; result below)

Only 2-4% of the hands are pots where the hero and two others see the flop (360 hands per table,
`tag_v3` in the hero's seat). A 500-deck match would hold roughly 260 of them, fewer than the 658 of the second
cloud run, whose interval was ±3.1 bb. So only the multiway hands are compared:

* `multiway_ab.py --preflop ring6-100bb --reads 500 --no-plain --iters 200 --turn-iters 200
  --river-iters 300 --seed 0 --hands 1000`, per table. Every hand is played with the rule; those in which the
  rule made a multiway decision are played again with the search and reads, same cards. Reads: 500 hands
  beforehand, then frozen. Pots of four or more count too, and are the same in both arms at first,
  because the search only takes three players.
* Six seats, 100bb. Tables, the leakiest first as Ruiqi asked: **soft** station, maniac, passive, nit, station;
  **mixed** tag, lag, nit, station, maniac; **hard** tag, tag, lag, lag, nit (all `_v3`).
* 3,000 multiway hands in all; played to the end, whatever the numbers look like on the way.
* **Passes if** reads − rule, pooled over the three tables, has a 95% interval **above 0**, there is no
  crash, and the mean decision takes at most 10 s. The usual rule (mean above 0, lower bound at least −20 bb/100)
  is no test here: with so few multiway hands almost any result would keep that lower bound. If the mean is above 0 but the
  interval is not, it is not adopted.
* Also reported: every table, bb/100 over all hands, the slowest decision, and how much of the
  result hangs on the ten largest hands (v3 folds too little to 3-way overbets, which the search could milk).
* Then 50 decks per table of the whole game (`ring_vs_bots.py --hero offset --multiway-search`), only to
  see that nothing breaks and how long decisions take.
* Passing does not put it live; that is a separate question to Ruiqi.

Code on the PC: this branch merged with 891cf63 (PR #16), in the worktree `multiway`. Task
`apai-multiway-v3`, after the raise-reads and human-bots runs. A cloud trial with both
kinds of tables (4 seats, seed 900, 28 hands) ran without errors, including a restart; it says nothing about the result.

### Speed in real hands (2026-12-24, about 13:10 PC time)

Ruiqi: not so many hands, this is mainly a speed test. So instead of the match above, 50 multiway
hands per table (same script, seed 0; this branch at 1fe1fe6 merged with 891cf63), all three tables at once,
with two raise-reads runs on the same GPU. It took under 4 minutes, no crash.

| Table | decisions | seconds in all | slowest decision | solves flop / turn / river | seconds per solve |
| --- | --- | --- | --- | --- | --- |
| soft | 178 | 207 | 4.8 | 46 / 19 / 9 | 2.7 |
| mixed | 169 | 188 | 4.5 | 43 / 19 / 4 | 2.7 |
| hard | 182 | 208 | 4.1 | 54 / 22 / 9 | 2.4 |

* Fast enough: every decision under 5 s, reads included.
* In 22 of the 150 hands the search gave up at once because four or more saw the flop; the rule played them.
* Reads − rule: +2.03 ± 3.46 bb per multiway hand. Too few hands to say anything about strength.
* At this speed the full 3,000 hands would take about 80 minutes. These 150
  results have been seen, so the full match uses another seed (1).

### Result of the match on the v3 bots (2026-12-24, 13:19-14:56 PC time): passed

Ruiqi's go ("开"). As written above, with seed 1 and without waiting for the other runs on the PC. Same code as the speed run.

| Table | multiway hands | reads − rule, bb per multiway hand | bb/100 over all hands |
| --- | --- | --- | --- |
| soft | 1002 | +2.40 ± 1.87 | +16.0 |
| mixed | 1000 | +2.60 ± 1.67 | +13.4 |
| hard | 1000 | +2.61 ± 1.54 | +8.4 |
| **all** | **3002** | **+2.54 ± 0.98** | **+11.6** |

* **By the rule: passed.** The pooled interval is above 0 (and so is every table's), there was no program error, and
  decisions took 1.2 s on average.
* Not a matter of a few big hands: eight of the ten largest differences went against the search, and without these ten the
  sum is higher. With every hand capped at ±20 bb the mean is +1.05 ± 0.32 (error over hands, not decks).
  The two arms ended with different chips in 1,200 of the 3,002 hands.
* Slowest decision 7.0 s in the match (counters since the restart), 7.2 s in the full games.
  Those (300 hands per table) ran without trouble; at −28 ± 66 bb/100 they say nothing about strength.
* The PC ran out of memory at 13:29 (another project held about 30 GB). The watchdog stopped the three tables and went on five
  minutes later from the saved decks. The two raise-reads runs were stopped and restarted by theirs as well.
* 283 of the 2,631 hands since the restart were given up by the search, mostly four or more players on the flop.

What it does not show: the bots never adapt, and people may. And the reads came from 500 hands on every opponent. **At the start of a
real game there are none**, and in the cloud the search without reads lost a little to the rule (old bots).

### New opponents (written before the run)

Ruiqi's go: 2026-12-24, 15:42 PC time ("先补测，再决定").

The same three tables and 1,000 multiway hands each, seed 2, `--reads 100` and without `--no-plain`: the search with reads from 100
hands and the search without reads, both against the rule. An arm counts as good if its pooled interval is above 0.

* Both good: the search can be used from the first hand.
* Only the 100-hand reads good: used once every opponent in the pot has been seen for 100 hands, before that the rule.
* Neither: only from 500 hands.

Played to the end, whatever the numbers look like on the way; the full games are not repeated. As before, a crash or a mean decision
over 10 s fails the arm. Results in `experiments\multiway-v3-new`.

Either way it goes live only if Ruiqi says so, with a switch to turn it off.

### Result for new opponents (2026-12-24, 15:43-18:20 PC time): both arms passed

| Table | multiway hands | search − rule, bb per multiway hand | search with 100-hand reads − rule |
| --- | --- | --- | --- |
| soft | 1000 | +0.50 ± 1.45 | +1.10 ± 1.38 |
| mixed | 1002 | +1.53 ± 1.44 | +0.98 ± 1.39 |
| hard | 1000 | +1.21 ± 1.77 | +1.80 ± 1.79 |
| **all** | **3002** | **+1.08 ± 0.90** | **+1.29 ± 0.88** |
| bb/100 over all hands | | +4.8 | +5.7 |

* **By the rule: both good, so the search can be used from the first hand.** Both pooled intervals are above 0, no program
  error, no stop; decisions took about 1.2 s on average, 6.9 s at most.
* It is close. The three tables were dealt from the same seed; with equal deck numbers counted as one group the errors are
  ± 0.99 and ± 0.97, still above 0 (lowest: +0.09 for the search without reads).
* With every hand capped at ±20 bb: +0.36 ± 0.32 and +0.40 ± 0.32. So most of the mean comes from big pots, but not from a few of
  them: without the ten largest differences both means are higher (+1.28 and +1.53).
* Reads from 100 hands against none: +0.21 ± 0.53, no difference to be seen. With reads from 500 hands (other decks) the gain over the rule was
  +2.54 ± 0.98.
* The search gave up 72-107 hands per table, those with four or more on the flop.

What it does not show: only six seats and 100bb were played, against bots that never adapt.

### In the live server

`live_server.py --multiway-search` (default on; `--no-multiway-search` is the old rule), passed on to the agent for 3+ players with the live reads.
Ruiqi's go: 2026-12-27, 18:43 PC time ("接进实盘"). It takes effect when the server on the PC is updated and restarted.
Tried in the cloud through the live agent itself, 4 seats, v3 bots, heads-up solves left out: 376 hands with the search, 24 searched decisions,
no errors, slowest 6.6 s.

### Against the Pluribus copy (written before the run, not started)

A second, stronger opponent for later: the multiway search against five Sharingan
([the bot](sparring-sharingan.md)). The live settings broke even with it (+1.6 ± 29 bb/100);
the question is whether the search does better than the rule.

* **M5** = `--hero offset --multiway-search`, everything else as in **R5** (`--hero offset`), which has
  already played: 1000 decks × 6 seats, 100bb, seed 0, B-local without search. Same cards, so M5 − R5
  is paired by deck. The search code is newer than R5's; without `--multiway-search` the hero is meant to be the same.
* Said afterwards: M5 − R5 in bb/100 with its 95% interval (`compare_ring.py`). "Better" if the interval
  is above 0, "worse" if it is below 0, else "no clear difference". Then the same on the multiway hands only
  (`multiway_hands.py`), decision time, fallbacks, crashes.
* **It does not decide adoption.** That stays with the match against v3. A lower
  bound under −20 bb/100 here is a warning to look into first.
* Known limits: five copies of one program; it has holes against bet sizes it does not know; and
  it folds a lot before the flop, so there may be few multiway pots and a wide interval.

If it passes, putting it live is a separate question to Ruiqi.

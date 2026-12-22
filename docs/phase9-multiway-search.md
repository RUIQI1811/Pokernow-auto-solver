# Phase 9: multiway flops, solved the way Pluribus did

Ruiqi asked on 2026-12-22 what Libratus and Pluribus offer us, and chose "plan and prototype
first" for multiway pots. **Default off; the live server cannot switch it on yet. No match
result: nothing here says it wins more than the rule.**

## Today

When three or more players see the flop, `RingGtoAgent` / `RingOffsetGtoAgent` do not solve.
A rule compares our share of the pot with fixed thresholds against the *preflop* ranges, never
bluffs, and keeps doing so after the pot comes down to two players. Among the bots 15-25% of
flops are 3-way and 1-3% have four or more players (docs/phase7-six-max.md).

## What Pluribus did, and what we take

Sources: depth-limited solving paper ([arXiv 1805.08195](https://arxiv.org/abs/1805.08195),
read in full except the appendices) and the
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
* `scripts/ring_vs_bots.py --multiway-search` (match flag),
  `scripts/probe_multiway_search.py` (speed, and distance from GTOpen's full 3-way solve).

Known gaps: everyone is given the shortest stack (no side pots); reads are **not** used while
three players are in; preflop is unchanged.

## Checks in the cloud (CPU)

**Does the solver solve the right game?** River, same tree in both (148 nodes), GTOpen to a
0.19% gap. With 1000 iterations the action frequencies at the six decisions checked are within
7 points of GTOpen's (within 3 on the last five), hand by hand 9% of the play differs, mostly
hands that are indifferent. At the default 200 iterations 13% differs.

**How good is stopping at the end of the street?** Turn Qs8h3d5c, ranges of three typical
callers, GTOpen solved to the river (gap 0.52%, 343 s on 3 CPU threads; ours takes about 8 s).
Share of the play that differs, average of six decisions, 800 iterations, 2 seeds:

@@TURN@@

The street's overall frequencies come out close (first player checks 76% in the full solve,
74% in ours; after two checks the last player checks 61% / 56%). The rule is far off where it
bets (26-44% differs, against 12-21% for the search at 300 iterations) but not where it faces a
bet (10-23% against 15-27%): there the search is no closer than the rule.
**The four styles did not measurably help on these spots** compared with simply checking
the hand down. They stay because they are the point of the method against players who adapt,
but this is not evidence for them.

**Speed.** One solve at 200 iterations: @@SPEED@@
Four players take about four times as long as three, hence the rule there. The PC is not
measured yet.

**Small match, rule against search** (no reads in either arm, 4-handed 100bb, same cards and
same random numbers; only hands where the rule made a multiway decision are replayed):

@@AB@@

## Next steps (each needs its own go)

1. **Speed on the PC** (about 10 minutes, after the two tests now queued there):
   `python scripts/probe_multiway_search.py --preflop ring6-100bb --boards 5`. Limit: our solve
   ≤ 5 s on wide flops, so a decision stays inside the 10 s rule. If GTOpen's GPU 3-way turn
   and river take ≤ 3 s, use them for those streets.
2. **Reads in multiway pots.** A read fits the method naturally: instead of choosing freely
   among the four styles, a known calling station plays on mostly in the call style, and his
   decisions on the street are locked to his read, as heads-up. The rule beats the bots partly
   because it never folds to maniacs and never bluffs stations; plain search gives that up.
3. **Match on the PC** against the live version (R6 settings), written down before it runs:
   lineups mixed / soft / hard, 500 decks, seed 0, `--save-hands`, arms
   `--hero offset` and `--hero offset --multiway-search`. Usual rule: pooled paired mean > 0,
   95% lower bound ≥ −20 bb/100, mean decision ≤ 10 s, no crash. Only then the live server.

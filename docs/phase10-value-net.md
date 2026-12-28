# Phase 10: a value network for the turn (ReBeL's idea on hold'em)

Ruiqi asked on 2026-12-23 to try to bring [ReBeL](https://github.com/facebookresearch/rebel) in.
**Prototype. The network passes its accuracy bar (0.26% of the pot on 12 flops it never saw; bar 0.5%).
Nothing in the live server or in any agent uses it.** The first check said it failed; that check was
wrong, see "Second round".

## What can be taken from ReBeL

* The released code is Apache-2.0 but plays Liar's Dice only. The rules are written into the
  C++ (hands, tree, payoffs) and the network's input is sized by dice and faces. There is no
  poker part and no poker checkpoint, so there is nothing to plug in, and no code is copied.
* The idea carries over: solve only the next few moves, and let a network say what every hand
  is worth after them, given the *whole ranges* of both players. The ranges have to be an
  input because a hand's value depends on what the opponent can hold.

## Where it could help here

* **The flop** is the expensive street: its tree runs to the river. Of the live solves only
  the flop needs it; a turn or river tree is small.
* A network at the start of the **river** would save little: with our sizes a river tree has a
  handful of nodes, about as cheap as one network call. At the start of the **turn** it
  replaces the turn and river for every turn card, which is nearly the whole tree. So the
  turn is where it goes.
* It fits how reads are used today: in a flop solve only the opponent's *flop* decisions are
  locked to the read (`later_cards 0`), and turn and river stay at equilibrium. That is what
  the network learns.

## Prototype

* `apai.solvers.value_net.TurnNet`: value of all 1326 hands of both players in pots, from the
  board, the stack-to-pot ratio and both ranges. It learns the *difference* to simply
  checking the hand down, and the two players' values are made to add up to the pot.
* `apai.solvers.value_net.FlopNetSolve`: CFR on the flop betting only (`FLOP_TREE`: bet 33%,
  raise pot), network values for each of the 49 turn cards.
* `scripts/value_net.py gen | train`: turns solved to the river by GTOpen (same later-street
  sizes as `FLOP_TREE`), then supervised training. First round: made-up ranges (preflop
  ranges, bent, then filtered by random flop play). Second round, ReBeL's loop: the ranges
  that come up inside flop solves with the network of the first round.
* Covered: heads-up, 100bb, limped, raised (2 and 3 bets preflop) pots. Not covered: 4-bet
  pots (all-in on the flop), other depths, more players.

Unlike ReBeL, the answers come from full solves to the river and not from the network itself,
which is possible because our turn trees are small.

## Check, written before the run

`scripts/value_net_check.py`: 8 flops kept out of the training in every suit pattern
(Kh7d2c, AsQd4c, 9h8h6c, 7s7d3c, 5c4h2d, Td8d6d, KsJs5h, Ad9s9c), raised pot (5bb pot, 97.5bb
behind). The measure is the **cost** of a flop strategy: lock it for one player, let GTOpen
re-solve everything else, and see how much of the pot he loses against the full solve. Compared:
the network, the hand checked down after the flop (no network), and GTOpen itself with 50
iterations (what live spends on a flop with a read: 20 before the lock, 30 after).

* The network passes if its mean cost over the 16 cases is **at most 0.5% of the pot** (the
  accuracy we accept in the flop library) and clearly below checking down.
* The reference and every locked game are solved from scratch for up to 120 iterations (about 0.2% of
  the pot). Two earlier tries were stopped because the measurement was wrong, not the network: they
  went on from the reference after locking, stayed 1-3% away from a solution, and gave impossible
  negative costs. On a turn spot the corrected method costs a strategy locked onto itself 0.00%.
* If it passes, the next question is whether it is *useful*: seconds per solve against GTOpen
  on the same machine. Only then is a test on Ruiqi's PC worth asking for.

## First result (2026-12-23, cloud CPU, 4 cores): costs measured against the wrong game

Mean cost 0.86% of the pot over the 16 cases, against the 0.5% bar. **The costs in this section are
not valid for the network** (see "Second round"); data, value errors and speed are.

Data: 8,000 turns with made-up ranges, 5,300 from flop solves with network v1 (ReBeL's
loop), about 75 minutes on 4 cores. Training: 13 minutes.

**Value error** (reach-weighted, percent of the pot at the turn; 400 turns out of flop solves, not
trained on): checked down 21.2, v1 (made-up ranges only) 3.3, v2 (both) 2.8. v2 is the one checked.

**Cost of the flop strategy**, percent of the 5bb flop pot (locked games solved to 0.09-0.22%):

| Flop | out of position | in position |
| --- | --- | --- |
| Kh7d2c | 0.48 | 0.10 |
| KsJs5h | 0.82 | 0.09 |
| AsQd4c | 0.46 | 0.05 |
| Ad9s9c | 0.32 | 0.27 |
| 9h8h6c | 2.05 | 0.38 |
| 5c4h2d | **5.27** | 0.79 |
| 7s7d3c | 0.79 | 0.28 |
| Td8d6d | 1.02 | 0.56 |

**The other two candidates**, measured on four of the flops only (Kh7d2c, KsJs5h, 9h8h6c, 5c4h2d;
time), mean of the 8 cases:

| | cost, % of pot |
| --- | --- |
| checked down after the flop (no network) | 7.7 |
| network v2 | 1.25 |
| GTOpen, 50 iterations (what live spends) | 0.19 |

**Speed**, same machine, 4 threads: network 1.7 s to set up the flop + 4.8 s for 100 iterations;
GTOpen about 59 s for 50 iterations and 140 s for 120. So 9 to 20 times faster on a CPU. A GPU was
not measured.

**Would more data fix it?** Same network, held-out error by number of training turns:

| turns | 1,700 | 3,400 | 6,800 | 13,300 |
| --- | --- | --- | --- | --- |
| error, % of pot | 3.05 | 2.71 | 2.34 | 2.12 |

Each doubling removes about 12%. If that went on, halving the error would take roughly 50 times the
data (40-60 hours at this speed on the cloud cores). A better network or more weight on raised
pots may be cheaper (a first try at both: "Second round").

## Second round (2026-12-23/24)

**The first check above was wrong, and against the network.** After a flop bet or raise that is
called, GTOpen lets the out-of-position caller lead the turn only at sizes listed as "donk", and `FLOP_TREE`
lists none. The training turns are solved on their own, where he may lead. So the reference and
the network played different games on two of the five ways the flop can end. On 5c4h2d the network was 11.6% of the
pot off after bet, raise, call; with leads allowed in the reference (`CHECK_TREE`) it is 3.1%.
Leads allowed is also what live does: it solves every turn on its own.

### Rule for network v3, written before its test

v3: a small extra network per hand (`--mix 32`) and 1,800 more turns, from flop solves in which
one line is made attractive (`gen --bend`), mostly raised pots. Its held-out error on turns from flop solves is 2.6%
against 2.8%, but on the CPU it takes 17 s per 100 iterations against 5 s. Both are tested on four
flops nobody has looked at (6h5s3d, QcTc9d, 7c6c2c, KcQd9s). It replaces v2 only if
its mean cost is at least 0.05% of the pot lower.

### Result

Cost of the flop strategy, % of the pot (out of position / in position), reference with turn leads:

| Flop | v2 | v3 |
| --- | --- | --- |
| Kh7d2c | 0.35 / 0.18 | |
| KsJs5h | 0.40 / 0.05 | |
| AsQd4c | 0.30 / 0.11 | |
| Ad9s9c | 0.18 / 0.43 | |
| 9h8h6c | 0.27 / 0.21 | |
| 5c4h2d | 0.28 / 0.24 | |
| 7s7d3c | 0.30 / 0.28 | |
| Td8d6d | 0.17 / 0.30 | |
| 6h5s3d (new) | 0.27 / 0.15 | 0.19 / 0.16 |
| QcTc9d (new) | 0.44 / 0.24 | 0.37 / 0.20 |
| 7c6c2c (new) | 0.16 / 0.25 | 0.11 / 0.21 |
| KcQd9s (new) | 0.54 / 0.08 | 0.66 / 0.12 |
| mean of the 4 new | 0.264 | 0.252 |

* **v2 passes**: 0.25% on the eight flops of the check, 0.26% over all 12 (24 cases, worst
  0.54%). GTOpen with 50 iterations, what live spends, costs 0.19% (four flops, in its own tree).
* **v3 does not replace it**: 0.012% better, the rule asked for 0.05%, and it is
  3.5 times slower.

## What it means

* On a CPU the network gives a flop about as good as live's in 6.5 s instead of 59 s. The PC
  solves on its GPU and plays a hand in 1.3-1.9 s, so heads-up there is little time left to win. The
  network on that GPU was not measured.
* It cannot replace the live flop solve yet: `FlopNetSolve` has no locks to a read, and the read
  is where our winnings come from.
* It is worth most where the full solve does not fit: 3-way flops (15.5 GB in GTOpen,
  docs/phase9-multiway-search.md), whose search now ends in a made-up rule. That needs a
  three-player network and 3-way turn solves as answers, which are far slower to make. That about
  14,000 turns were enough here makes it look more feasible than after the first check.
* Other known gaps: 100bb only, no 4-bet pots, one bet size per street as `FLOP_TREE` has.

## Three players (2026-12-24)

Ruiqi: "做三人版" (make the three-player version). A cloud prototype, off by default, no live change.

**Game.** 100bb, three players see the flop. `FLOP_TREE` for everybody: flop bet 33%, raise pot, one
raise; turn bet 66%; river bet 75%. The network values the turns that three players see; when one has
folded, the heads-up network (v2) takes over, whose tree is the same.

**Training answers.** GTOpen's three-player solver needs about 50 s for such a turn on one core.
`tools/multiway_cfr` (new, Rust, no dependencies) needs about 3 s. It keeps every combo. Its one
approximation: how many pairs of opponents' hands share a card is worked out per group of
equal hands and not per hand.

**Pieces.**

* `apai.solvers.multiway_cfr.MultiwayCfr`: Python side of that solver.
* `apai.solvers.multiway_net.MultiTurnNet`, `MultiFlopNetSolve`: the network and the flop solver.
* `scripts/multiway_net.py lines | gen | train`: three-way flops out of 3- and 4-handed preflop
  solves; turns with made-up ranges, then turns out of flop solves with the first network.
* `scripts/multiway_net_check.py`: the check below.

### Check, written before any network was trained

Four flops that are in no training data and that no earlier check used: Js8s4c, 8d8h4s, AhKd5h,
Th6d4s. Three-handed, button opens, both blinds call (7.5bb pot, 97.5bb behind).

A full three-way solve of this tree does not fit in the cloud's memory. The measure is therefore
the **gain**: given the flop strategy of all three players, every way the flop can end with every
turn card is solved to the river (30 iterations). Then: what could each player win by playing the
flop differently, the other two unchanged, with best play afterwards? In percent of the pot, mean of
the three players; an equilibrium flop has 0. This is stricter than the heads-up cost above in one way
(it finds the best answer to the candidate) and looks at the flop only.

Compared: the network; the hand checked down after the flop; and the search of phase 9
(`MultiwaySolve`, no reads, its default 200 iterations) on the same flop tree.

* The network passes if its mean gain over the four flops is **at most 1.0% of the pot** and lower than
  the search's. (The heads-up bar was 0.5%; three-way solves of GTOpen itself were stopped at
  0.5-0.8% in phase 9.)
* If it passes, the next step is to connect it to the multiway agent, with reads, and to play the
  phase 9 match against it. That is a separate question to Ruiqi, and so is any PC run.

### First round: 1.4%, not passed

Training data: 4,950 turns with made-up ranges, 4,313 out of flop solves with the first network. Value
error on held-out flops, percent of the pot: 3.0 (first network 4.0, checked down 16.1).

Mean gain, percent of the pot (100 iterations of the flop solve):

| Flop | network | phase 9 search | checked down |
| --- | --- | --- | --- |
| Js8s4c | 1.10 | 9.26 | 31.0 |
| 8d8h4s | 1.49 | 10.52 | 25.9 |
| AhKd5h | 1.75 | 8.06 | 25.7 |
| Th6d4s | 1.28 | 10.97 | 29.4 |
| **mean** | **1.40** | **9.70** | **28.0** |

Where the rest comes from (two other flops, Qs7s3d and AcTd6h): about three quarters of the value error,
weighted by how often it matters, is in the turns with **two** players left, which the heads-up network
values. It never saw ranges that come out of a three-way flop. Another part (about 0.3%) is the flop
solve itself: its own gap is 0.32% after 100 iterations and 0.14% after 200.

### Second round, written before the run

New data from flop solves with both networks, with the ends that matter coming up more often; the
heads-up network gets its own copy trained on turns out of three-way flops (v2 stays as it is for
heads-up). Then the same check and the same bar with 200 flop iterations, on four flops no three-player
work has used and that are in no training data: Kh7d2c, 9h8h6c, 5c4h2d, Td8d6d.

### Second round: 1.19%, not passed

12,500 three-player turns in all (3,100 new) and 11,800 two-player turns for the copy of the heads-up
network. Value error on held-out flops: 2.7% of the pot with three players left, 2.5% with two. None of
the four flops, in any suits, is in the training data.

Mean gain, percent of the pot:

| Flop | network | phase 9 search |
| --- | --- | --- |
| Kh7d2c | 0.82 | 6.41 |
| 9h8h6c | 1.32 | 6.10 |
| 5c4h2d | 1.18 | 9.16 |
| Td8d6d | 1.44 | 6.84 |
| **mean** | **1.19** | **7.13** |

The network is far closer to an equilibrium flop than the search on all eight flops of both rounds, but
it **misses the 1.0% bar both times**, and the bar stays as written. The work stops here: no third round,
no agent uses it, live unchanged. The rounds used different flops and different iteration counts, so
1.40 to 1.19 does not measure what the new data alone gave.

Speed: 27-39 s for 100 flop iterations on 4 cloud cores, so about a minute for the 200 used here
(the search: 2-4 s). On Ruiqi's PC (2026-12-25, `scripts/multiway_net_speed.py`, four flops, two runs), with
two heads-up matches using the same GPU:

| Device | iterations | mean | range |
| --- | --- | --- | --- |
| RTX 5070 Ti | 100 | 9.5 s | 7.0-11.2 s |
| RTX 5070 Ti | 200 | 17.2 s | 13.1-21.5 s |
| CPU, 4 threads (one flop) | 100 | 20.0 s | |

Add 1-1.6 s per flop to set up the board. The search of phase 9 took 2.6 s per solve on the same PC. So the
200 iterations of the check do not fit in 10 s per decision; the GPU was not measured idle. The GPU is
only about twice as fast as four CPU threads. One iteration makes thousands of small tensor operations
(node by node), so batching nodes is the likely way to speed it up; not tried.

GPU and CPU play differed by up to 0.067 in mean action frequency at one decision. Changing the ranges by
one part in 10 million on the CPU alone moves it by 0.03-0.05, at decisions reached less than 0.5% of the
time, while the players' values move by at most 0.08% of the pot. So rounding probably explains it; where
the GPU's difference sits was not checked.

### What a match would still need

Not planned after this result; written down in case it is picked up.

* **Reads.** Hold an opponent to his fold / passive / aggressive shares at his flop decisions, as
  `MultiwaySolve._fit_lock` of phase 9 does. That fit needs the values and reaches of a node, and the flop
  solver here has both, so it is a port plus tests. It would only cover the flop: the networks assume
  equilibrium play on the turn and river, so a player who calls too much there is not exploited in the
  flop solve. The phase 9 search does use reads for the rest of the hand. Curing that means giving the
  networks the read as an input and new training data, which is as much work as this whole prototype.
* **Three-player turns and rivers.** Either the phase 9 search, which is there and has reads, or the
  solver in `tools/multiway_cfr` (about 3 s per turn on one core). The latter needs a Windows build, not
  tried, and can lock whole strategies on the first street only, so the same fit has to be added.
* **Speed**, first of all: 200 iterations take 17 s on the PC's busy GPU, and the limit is 10 s.
* Pots with four or more players stay with the current rule. Stacks other than 100bb were trained only
  as far as the turns above cover them.

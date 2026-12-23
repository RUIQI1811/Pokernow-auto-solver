# Phase 10: a value network for the turn (ReBeL's idea on hold'em)

Ruiqi asked on 2026-12-23 to try to bring [ReBeL](https://github.com/facebookresearch/rebel) in.
**Prototype, tried and not adopted: fast, but it missed the accuracy bar set beforehand. Nothing in
the live server or in any agent uses it.**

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

## Result (2026-12-23, cloud CPU, 4 cores)

**The network does not pass: mean cost 0.86% of the pot over the 16 cases, against the 0.5% bar.**
Not adopted, nothing in any agent or the live server uses it.

Data: 8,000 turns with made-up ranges, 5,300 from flop solves with the first network (ReBeL's
loop), about 75 minutes on 4 cores. Training: 13 minutes.

**Value error** (reach-weighted, percent of the pot at the turn; 400 turns out of flop solves, not
trained on): checked down 21.2, first network 3.3, second network 2.8.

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

Nine of the 16 are within the bar; the median is 0.47. The bad ones are the big blind on low, connected flops.
The network has the button raise a bet too rarely (12% against 26% on 5c4h2d), so betting into
him looks better than it is (38% against 26%). Likely reason: after a raise the pot is five
times the flop pot, so an error of 3% of *that* pot is about 15% of the flop pot.

**The other two candidates**, measured on four of the flops only (Kh7d2c, KsJs5h, 9h8h6c, 5c4h2d;
time), mean of the 8 cases:

| | cost, % of pot |
| --- | --- |
| checked down after the flop (no network) | 7.7 |
| the network | 1.25 |
| GTOpen, 50 iterations (what live spends) | 0.19 |

So the network carries most of what the later streets are worth, and is still well behind the
solver we have.

**Speed**, same machine, 4 threads: network 1.7 s to set up the flop + 4.8 s for 100 iterations;
GTOpen about 59 s for 50 iterations and 140 s for 120. So 9 to 20 times faster on a CPU. A GPU was
not measured.

**Would more data fix it?** Same network, held-out error by number of training turns:

| turns | 1,700 | 3,400 | 6,800 | 13,300 |
| --- | --- | --- | --- | --- |
| error, % of pot | 3.05 | 2.71 | 2.34 | 2.12 |

Each doubling removes about 12%. If that went on, halving the error would take roughly 50 times the
data (40-60 hours at this speed on the cloud cores). A better network or more weight on raised
pots may be cheaper; neither was tried.

## Second round (2026-12-23/24)

**The first check above was wrong, and against the network.** After a flop bet or raise that is
called, GTOpen lets the out-of-position caller lead the turn only at sizes listed as "donk", and `FLOP_TREE`
lists none. The training turns are solved on their own, where he may lead. So the reference and
the network played different games on two of the five ways the flop can end. On 5c4h2d the network was 11.6% of the
pot off after bet, raise, call; with leads allowed in the reference (`CHECK_TREE`) it is 3.1%.
Leads allowed is also what live does: it solves every turn on its own.

### Rule for a second network, written before its test

Second network: a small extra network per hand (`--mix 32`) and 1,800 more turns, from flop solves in which
one line is made attractive (`gen --bend`), mostly raised pots. Its held-out error on turns from flop solves is 2.6%
against 2.8%, but on the CPU it takes 17 s per 100 iterations against 5 s. Both are tested on four
flops nobody has looked at (6h5s3d, QcTc9d, 7c6c2c, KcQd9s). It replaces the first one only if
its mean cost is at least 0.05% of the pot lower.

## What it means

* For heads-up it is not worth going on: the PC already plays a hand in 1.3-1.9 s including the
  flop solve, so there is little time to win and accuracy to lose. Earlier tests also showed that a
  finer flop solution moves little against our opponents.
* It could pay where the full solve does not fit at all: 3-way flops (15.5 GB in GTOpen,
  docs/phase9-multiway-search.md), whose search now ends in a made-up rule. That needs a
  three-player network and 3-way turn solves as answers, which are far slower to make.
* Known gaps if it is picked up again: no locks to a read in `FlopNetSolve`, 100bb only, no 4-bet
  pots, turn solves use one bet size per street as `FLOP_TREE` does.

# Phase 10: a value network for the turn (ReBeL's idea on hold'em)

Ruiqi asked on 2026-12-23 to try to bring [ReBeL](https://github.com/facebookresearch/rebel) in.
**This is a prototype. Nothing in the live server or in any agent uses it.**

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

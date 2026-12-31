# Phase 14: a read that starts at GTO

Ruiqi, 2026-12-31, about the read of phase 13: "我要的读牌是你现在哪怕遇到一个新的人，然后他有新的打法，你也能读牌", and "如果还不了解它，要按照 GTO 来打 … 反正这个标准打法不是通过跟这个 … 五千四百个真人的牌局拟合出来的机器人的那个打法".

So: a new opponent gets GTO, only his own hands may move the play away from it, and a style that nobody in the data has must be readable too. Off by default
(`--read-start gto`); live is unchanged.

## What was wrong with the phase 13 read

| Flaw | What happened |
| --- | --- |
| It starts as the average of 5,400 people | the answer to a stranger was the answer to those people. Live hides this with a ramp (GTO for 25 hands, full trust at 200), but the ramp counts hands, it does not look at them |
| It trusts itself equally against everyone | someone who really plays GTO is "exploited" with 75% trust after 200 hands |
| It only knows styles that those people had | a strange habit is explained by the nearest ordinary person |
| Old hands count forever | a player who changes his style after 300 hands is still read as the old one for hundreds of hands |

## The new read

The same small network and the same way of using it in the solver as in docs/phase13-trained-read.md. Four things are different.

* **Zero is GTO.** The network also learned from 40,000 hands of our own plain GTO agent, and that player has the vector zero. A new opponent
  starts there. How far people and made-up players lie from zero, and in which directions, is known from training, so his own hands move him quickly.
* **Trust has to be earned.** After every update the read asks: do his hands look more like the player I have fitted, or like GTO? Each group of hands is judged by the read as it was
  *before* them. The trust is 0 while GTO explains him as well, and climbs to the full 0.75 as the odds against GTO grow (`PlayerRead.proof`; odds of 20 to 1 give 90% of it). There
  are two of them: his range follows from whole hands, his answers after the flop only from his play after the flop. An unusual bet *size* is no proof, only folding, calling and betting.
* **Strange players.** 2,800 made-up players took part in the training: a person or the GTO player with one to six random habits (`src/apai/agents/odd.py`), such as
  "never folds the button", "bets every river with nothing", "folds to big bets only", "loves one size". The room of styles is therefore much wider than that of the people.
* **Old hands fade.** With `--read-half-life 200` a hand counts half after 200 more hands, both for his style and for the trust.

It takes in new hands every 5 hands up to 25, then every 25, then (from 200) every 50.

### Training it again

```bash
# people: docs/phase13-trained-read.md. The GTO hands are the plain GTO arms of phases 6 to 11, without the seeds kept for the test below.
python scripts/train_read.py gto data/gto G3-s0.*.hands.jsonl:100 ... D200-G-s0.*.hands.jsonl:200 ...
python scripts/train_read.py odd data/odd --players 2800
python scripts/train_read.py train data/train --gto data/gto --odd data/odd --dim 20 --minutes 25 --out src/apai/modeling/gto_read.npz
python scripts/train_read.py prove data/test --half-life 200
```

Half of the made-up players start from the GTO of the previous version of the network, so the first version was trained without them.

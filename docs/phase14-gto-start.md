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
python scripts/train_read.py train data/train --gto data/gto --odd data/odd --dim 20 --minutes 9 --out src/apai/modeling/gto_read.npz
python scripts/train_read.py prove data/test --half-life 200
```

Half of the made-up players start from the GTO of the previous version of the network, so the first version was trained without them.

More passes over the data made it worse: the first full training (25 minutes, 19 passes) learned the players of the training by heart, and unseen people were
read worse at hands 25 to 200 than after 9 minutes (7 passes). The shipped file is the 9-minute one. That choice was made on the same unseen players as the first table below.

## Checks before any match

**Guessing what he does next.** Players that no training saw, followed hand by hand by the program's own `PlayerRead`. The number is the log chance given to what he really did
(fold, call or bet; whole hand), minus that of the live read with its ramp; above 0 is better than live.

| Opponents | hands 11–25 | 26–50 | 51–100 | 101–200 | 201–300 |
| --- | --- | --- | --- | --- | --- |
| 12 people | +0.80 | +0.49 | +0.36 | +0.11 | −0.00 |
| 12 `_v3` bots | +0.65 | +0.52 | +0.30 | +0.11 | +0.02 |
| 12 odd players | +0.73 | +0.43 | +0.32 | +0.18 | +0.16 |

* So it does not know ordinary people better in the end, it knows them sooner. The early lead comes from trusting him as soon as his hands allow it, where live waits for hand 200.
  Live's read at full trust from the first hand would be ahead at hands 26 to 50 (people +0.62), but that is the start from the average person that Ruiqi rejected.
* **After the flop**, where the play is changed, people are equal to live (within ±0.03), `_v3` bots +0.02 to +0.07, odd players +0.08 to +0.13.
* **A change of style** (12 people who each turn into an odd player after 300 hands): +0.43 at 50 to 100 hands after the change with old hands fading, +0.28 without. Fading costs nothing
  against players who stay the same.
* **Against our own GTO agent** (11 files kept out of the training): mean proof 0.15 to 0.26 at hands 11 to 50, 0.12 to 0.14 at 51 to 100, at most 0.05 after that. Live's ramp would
  trust its read there with 0.75.

**What it is worth on the river.** Both agents play the same 378 rivers against bots whose chances are known exactly, with the read as it stood at that hand (600 hands each, hands 1 to
600). Value over plain GTO, in bb/100 of all hands, with 95% intervals:

| Opponents | live − GTO | new − GTO | new − live |
| --- | --- | --- | --- |
| six `_v3` | +7.6 ±9.9 | +6.5 ±6.4 | −1.0 ±9.3 |
| `odd1`–`odd3`, `shift4`–`shift6` | +9.3 ±6.8 | +16.7 ±12.4 | +7.5 ±8.5 |
| a player who plays the network's GTO | −24.2 ±34.3 | −0.1 ±0.2 | +24.1 ±34.3 |
| all 13 | +5.9 ±6.1 | +10.7 ±6.4 | +4.8 ±6.4 |

Every new − live interval contains 0. Against the GTO player it does what was asked: it plays plain GTO. Against ordinary bots no gain is visible, against `maniac_v3` and `passive_v3`
it was behind (−19 ±34, −13 ±23). About 30 rivers per opponent cannot settle this; the match can.

## Starting from VPIP and PFR

Ruiqi, 2026-12-31: "我在跟一个对手打之前 可以看到对手的VPIP和PFR". The two numbers come from his own hands, so they may move the read away from GTO before the first hand.
`PlayerRead.tell(vpip, pfr, hands)` (`src/apai/modeling/preflop_stats.py`) looks for the player whose VPIP and PFR against us would be these. Without the numbers nothing changes.
Not connected to the live server or to a match yet: where the numbers come from, over how many hands, and whether they are heads-up numbers is still open. **Numbers from a
table with more players must not be used as they are**; everyone plays far fewer hands there.

Check on 20 people that no training saw: the numbers from their hands 301 to 600, scored on their hands 1 to 300. Gain in log chance per hand over plain GTO, trust included:

| Hands | whole hand, from GTO | whole hand, told | after the flop, from GTO | after the flop, told |
| --- | --- | --- | --- | --- |
| 1–5 | 0 | +1.11 | 0 | 0 |
| 6–10 | 0 | +0.76 | 0 | +0.01 |
| 11–25 | +0.82 | +0.97 | +0.01 | +0.02 |
| 26–50 | +1.01 | +1.04 | +0.04 | +0.04 |
| 51–100 | +1.06 | +1.08 | +0.09 | +0.09 |

So the hands he plays are known from the first hand instead of from about the tenth, and after 25 hands the numbers hardly add anything. They say almost nothing about his play after the
flop: there we keep answering like GTO until his own hands show more. Counting the numbers as 25 or as 100 hands gave the same result. Ten `_v3` bots look the same.

## Match (decided before running)

Heads-up at 100bb, both arms on the same decks, never used before (seeds 70 to 75 and 80 to 85).

```bash
C="--decks 500 --hand-seeds --save-hands --checkpoint 25 --flop-iters 60 --turn-iters 200 --river-iters 300 \
  --flop-library <flop_library> --out-dir experiments/gto-start --agent trained --trust 0.75"
V3="--seed 70 --opponents nit_v3,tag_v3,lag_v3,station_v3,maniac_v3,passive_v3"
ODD="--seed 80 --opponents odd1,odd2,odd3,shift4,shift5,shift6"
# A: live since 2026-12-31
python scripts/gto_vs_bots.py $C $V3 --tag A-s70 --trust-ramp 200
python scripts/gto_vs_bots.py $C $ODD --tag A-s80 --trust-ramp 200
# B: the read that starts at GTO
python scripts/gto_vs_bots.py $C $V3 --tag B-s70 --read-start gto --read-half-life 200
python scripts/gto_vs_bots.py $C $ODD --tag B-s80 --read-start gto --read-half-life 200
```

`scripts/pc/run_gto_start.py` runs it as the tasks `apai-gto-start-s70` and `-s80`, side by side. Not started; Ruiqi is asked first.

* **Opponents.** The six `_v3` bots stand for ordinary people. `odd1` to `odd3` have strange habits of their own; `shift4` to `shift6` turn into a different strange player every
  250 hands. Their numbers are simply the first six. They were chosen before the river check above, which used the same twelve bots on other cards; the rule below was not changed after it.
* **Score:** `compare_less_luck.py`, B − A, from the first hand on (no `--from-deck`: the start is what changed), all twelve opponents pooled. `compare_runs.py` is reported next to it.
* **B may go live if** the pooled mean of B − A is above 0 with the lower end of its 95% interval at −20 bb/100 or higher, the lower end over the six `_v3` bots
  alone is −20 or higher as well, and nothing crashed. Then Ruiqi is asked. Otherwise live stays as it is.
* **Also reported, does not decide:** each opponent, hands 1 to 100, the 100 hands after each change of style, the trust over time, seconds per hand, solver errors.

**Known weak spots of this test.** The odd bots draw their habits from the same distribution as the made-up players of the training (other players, and a different network under them), so
they are easier for B than a truly foreign style. The `_v3` bots come from the same 2009 hands as both reads.

## Limits

* Heads-up only, stacks of 40 to 400 big blinds. Everything else keeps the counted read.
* Before the flop we always play GTO, as in phase 13. The read changes the play from the flop on.
* What moves him away from GTO is his own play, but *where to* is filled in from the players of the training: after 25 hands nobody has seen his rivers, and the read
  guesses them from players who play the earlier streets as he does.

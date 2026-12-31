# Adaptive Poker AI

[中文](README.md) | English

An adaptive no-limit hold'em AI. It solves spots in real time with GTOpen, records how each opponent plays,
and shifts its strategy toward what it has read. On PokerNow it only shows suggestions, and you click every action
yourself. Use it only at private tables that you host and where every player knows about it.

The development rules and automatic checks are in [CLAUDE.md](CLAUDE.md) (in Chinese). Documents in `docs/` are partly in
English and partly in Chinese.

## How the live version plays today

| Players at the table | Play |
| --- | --- |
| 2 | Solves every street in real time against [a read trained on hands of people](docs/phase13-trained-read.md): a new opponent gets plain GTO for 25 hands, then the play leans on the read more with every hand of his, up to 200 hands. Above 400bb or below 40bb it uses the older counted read instead, which starts at hand 50 and gets more trust with more hands (at most 60%). When that one wants a river jam with a hand that beats less than 90% of all hands, it plays GTO |
| 3 to 9 | Looks up preflop play in tables solved beforehand. When two players see the flop, it also solves in real time, with the counted read but without the river guard above. Three players on the flop get the [multiway solve](docs/phase9-multiway-search.md), four or more get a simple rule |

All defaults are in `scripts/live_server.py`. Most features can be switched off with a flag.

Strength has only been measured in simulation, against bots. It has not been measured against people:

- Heads-up at 100bb against the `_v3` bots, which are fitted to hands of real people: before the river guard, the live version could
  not be told apart from plain GTO ([−1.4 ±12.5 bb/100](docs/phase12-low-variance-compare.md)). The river guard wins
  +11.9 ±2.8 bb/100 more than the same version without it, and the trained read
  another [+16.9 ±12.6 bb/100](docs/phase13-trained-read.md).
- Three-way pots at a six-player table, also against `_v3`: the multiway solve wins
  [+2.54 ±0.98 bb](docs/phase9-multiway-search.md) more per hand than the simple rule when it has 500 hands on each opponent,
  and +1.29 ±0.88 with 100 hands.
- The large leads measured earlier (for example +203 bb/100 heads-up) came from old bots that hardly ever fold. Do not read them as
  real strength.

## Use the live suggestions

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), and a Rust toolchain. An NVIDIA GPU is recommended. Without one
everything runs, but solves take much longer. For building on Windows and for CUDA, see the end of the
[GTO baseline](docs/phase3-gto-baseline.md) document.

1. Install the project and build the pinned version of GTOpen:

   ```bash
   uv venv && uv pip install -e ".[dev]"
   scripts/build_gtopen.sh ../GTOpen
   export GTOPEN_DIR=$PWD/../GTOpen
   ```

   On Windows, set `GTOPEN_BIN` to the path of `gto-server.exe` instead.

2. For tables of three or more, solve the preflop table once per table size. A table size without one gets no suggestions:

   ```bash
   uv run python scripts/solve_ring_preflop.py --players 6 --name ring6-100bb
   ```

   On a GPU with 16 GB, add `--max-raises 3` for 7 players and `--max-raises 2` for 8 or 9. Larger trees do not fit or take more than ten hours.

3. Optional: solve the heads-up flops in advance. Without this library, flops are solved in real time:

   ```bash
   uv run python scripts/build_flop_library.py --out ../flop_library --stacks 100 --lines 2-1,1-0,2-2-1
   ```

4. Install Tampermonkey in your own Chrome and add `userscripts/apai-suggest.user.js`.
5. Start the local server and keep its window open. If you did not build the flop library, leave out `--flop-library`:

   ```bash
   uv run python scripts/live_server.py --flop-library ../flop_library
   ```

6. Open your private PokerNow table and sit down. On your turn, the suggestion appears in the top-left corner of the table (in Chinese).

Reads are saved per opponent name in `live_reads.json` and picked up again next time.

## Modules

| Module | Location | Contents |
| --- | --- | --- |
| Core data structures | `src/apai/core/` | `Observation` / `Action` / `ActionRecord` / `HandHistory` |
| Simulator | `src/apai/env/` | No-limit hold'em for 2 to 9 players on PokerKit, with reproducible deals from a fixed seed |
| Agents | `src/apai/agents/` | Heads-up: plain GTO `gto_hu.py`, the trained read `trained_gto.py` (live), the counted read `offset_gto.py` (live, deep stacks). Three or more players: `ring_gto.py` |
| Opponent bots | `src/apai/agents/` | Rule bots `rule_based.py`, the `_v3` bots fitted to people `human_like.py`, bots with odd or changing habits `odd.py`, a third-party Pluribus re-implementation `sharingan.py` |
| Solving | `src/apai/solvers/` | GTOpen client, flop library, locks on the opponent's strategy, preflop ranges from reads, multiway pots `multiway.py` |
| Opponent modeling | `src/apai/features/`, `src/apai/modeling/` | Statistics by position and street, Bayesian profiles, detection of style changes, a read trained on hands of people |
| Evaluation | `src/apai/eval/` | Duplicate dealing with seat rotation, bb/100 with 95% confidence intervals, pairing checks, scoring with most of the luck removed `luck.py` |
| Data | `src/apai/data/`, `src/apai/storage/` | Import of exported PokerNow logs and PHH hands, hand storage in DuckDB |
| Live suggestions | `src/apai/live/`, `userscripts/`, `scripts/live_server.py` | A userscript reads the table and a local server answers with a suggestion, for 2 to 9 players |

## What has been tried

Look here before you try a new idea, and do not repeat a failed one unchanged. Each document has the rule, the numbers, and the reasons.

| Result | Idea |
| --- | --- |
| Live | [Offset GTO](docs/phase5-offset-gto.md), [earlier reads](docs/phase6-early-read.md), [trust that grows with hands](docs/phase6-trust-max.md), [preflop ranges from reads, with a limit for maniacs](docs/phase6-preflop-range.md), [tables of 3 or more, with reads](docs/phase7-six-max.md), [solving three-way pots](docs/phase9-multiway-search.md), [river jam guard](docs/phase12-low-variance-compare.md), [a read trained on hands of people](docs/phase13-trained-read.md) |
| Live settings kept for deep stacks | [200bb](docs/phase6-deep-200bb.md), [300 and 500bb](docs/phase6-deep-300-500bb.md) |
| Built, no match yet | [A read that starts at GTO and has to earn its trust from his own hands](docs/phase14-gto-start.md) (`--read-start gto`, off by default) |
| Failed, not adopted | [Confidence-interval locks](docs/phase6-ci-locks.md), [reads per bet size](docs/phase6-size-reads.md), [a tree with PokerNow's button sizes](docs/phase6-pokernow-tree.md), [a tree with three bet sizes](docs/phase6-multi-size-tree.md), [relative reads](docs/phase6-relative-reads.md), [solving with the real bet size, a fold curve, and separate reads for raises](docs/phase8-dynamic-size.md), [no read at all on the river](docs/phase12-low-variance-compare.md) |

Background and tools: [technology choices](docs/phase1-tech-selection.md), [GTO baseline](docs/phase3-gto-baseline.md),
[opponent modeling](docs/phase4-opponent-model.md), [the `_v3` bots](docs/phase11-human-bots.md),
[match scoring with half the error](docs/phase12-low-variance-compare.md), [river cross-check](docs/river-cross-check-poker-solver.md),
[Sharingan as a sparring partner](docs/sparring-sharingan.md).

## Simulations and matches

```bash
uv run pytest
# six players, blinds 1/2, 100bb: six _v3 bots play 300 decks (1,800 hands with seat rotation)
uv run apai sim --players 6 --decks 300 --agents tag_v3,lag_v3,nit_v3,station_v3,maniac_v3,passive_v3
# plain GTO heads-up against one bot (needs GTOpen)
uv run python scripts/gto_vs_bots.py --opponents tag_v3 --decks 20 --tag try
```

There are three generations of bots. Names without a suffix, such as `tag`, hardly ever fold and no longer count for decisions. The `_v2`
bots fold to bets. The `_v3` bots are fitted to public hands that people played in 2009, and matches are now judged on them. For tables of three
or more, use `scripts/ring_vs_bots.py`. The procedure for a formal A/B match is in [`/ab-test`](.claude/commands/ab-test.md) (in Chinese).

## Verification

- `tests/test_differential_openspiel.py` checks the rules engine against OpenSpiel's `universal_poker` (ACPC rules). At tables of 2, 3, 6, and
  9 players with random stacks of 200 to 1,000 chips, the payoffs of 300 hands per table size agree. In split pots ACPC pays
  fractions and PokerKit pays whole chips, a difference of less than 1 chip per pot.
- `scripts/cross_check_poker_solver.py` checks GTOpen's river solves with another solver. All 42 spots agree.
- `scripts/soak.py` plays random hands and checks that chips are conserved: 0 errors on 2026-11-25 in 100,000 six-player,
  30,000 nine-player, and 30,000 heads-up hands.

## Conventions

- Seats 0..n-1 are fixed, and the button moves one seat clockwise every hand.
- Bet amounts always mean "raise to", the total for the street.
- `HandHistory.hole_cards` is the simulator's truth and is for analysis only. Opponent modeling may only use
  `HandHistory.public_view()`, which keeps only the cards shown at showdown.

# Phase 6: keep raising trust as the read grows

Ruiqi (2026-12-04): "打得越多 信的越多". Live play so far ramps trust 7.5% → 30% over the
first 200 hands and then stays at 30%. Ruiqi chose to let it keep rising: linearly from
30% at 200 hands to **60% at 1000 hands**, then flat.

`ramped_trust(trust, read_hands, ramp, trust_max, max_hands)` in
`src/apai/agents/offset_gto.py`; flags `--trust-max 0.6 --trust-max-hands 1000` on
`gto_vs_bots.py` and `live_server.py` (live default 0.6 since the check passed; 0 = off).

| hands behind the read | 50 | 100 | 200 | 400 | 600 | 800 | 1000+ |
|---|---|---|---|---|---|---|---|
| trust now (E) | 7.5% | 15% | 30% | 30% | 30% | 30% | 30% |
| new (T) | 7.5% | 15% | 30% | 37.5% | 45% | 52.5% | 60% |

The read refreshes every 200 hands, so trust only changes at 400, 600, 800, 1000.

## Check (decided before running)

* Same deals (`--hand-seeds`), 500 decks (1000 hands) per opponent, all 6 bots, seeds 0
  and 10. Benchmark settings as in docs/phase6-early-read.md, both arms with
  `--first-read 50 --trust-ramp 200`; `T` adds `--trust-max 0.6 --trust-max-hands 1000`.
* Measure: paired T − E bb/100 over hands 401–1000 (`--from-deck 200`; earlier hands play
  the same trust in both arms), pooled over bots and seeds, CI over deck blocks; per bot as
  well, maniac and LAG named in advance (they punish over-adjusting most).
* Switch live play to `T` if the pooled mean is above 0 and its 95% lower bound is
  ≥ −20 bb/100, with no agent crash. Otherwise keep `E`.
* Caveat: the bots never change style, which flatters more trust. Real players adapt, so
  a pass here is necessary, not sufficient; watch live results after switching.

## Result (2026-12-07; run.log ALL_DONE 2026-12-06 21:58 PT)

Paired T − E, hands 401–1000 (decks 201–500), 6 bots × seeds 0, 10 = 3600 decks; hole
cards matched on every hand.

* **Pooled: +11.9 bb/100, 95% CI −16.0 to +39.8** (bootstrap −16.0 to +40.0).
* Hands 401–600: +30.0 ± 40.4; hands 601–1000: +2.8 ± 36.6.
* Per seed: s0 −2.5 ± 39.5; s10 +26.3 ± 39.4.
* Per bot: nit −46.5 ± 54.6, TAG +17.8 ± 59.0, **LAG −15.0 ± 56.7**, station **+144.5 ±
  89.4** (only significant one, both seeds positive), **maniac +2.0 ± 85.1**, passive
  −31.3 ± 54.3.
* Health: 12 non-zero exits, all infrastructure (10 LOW_RAM watchdog stops, 1 disk full,
  1 runner restart), every run resumed and finished; offset/solve errors ≤ 8 per run
  (fallback to rule play). No agent crash.

**Decision: pooled mean > 0 and lower bound −16.0 ≥ −20, so the rule switches live play
to `T`** (`live_server.py --trust-max 0.6 --trust-max-hands 1000` is now the default).
Watch: the gain is mostly station; nit and passive lean negative and the gain fades after
600 hands. Bots don't adapt; real opponents may.

# Phase 6: keep raising trust as the read grows

Ruiqi (2026-12-04): "打得越多 信的越多". Live play so far ramps trust 7.5% → 30% over the
first 200 hands and then stays at 30%. Ruiqi chose to let it keep rising: linearly from
30% at 200 hands to **60% at 1000 hands**, then flat.

`ramped_trust(trust, read_hands, ramp, trust_max, max_hands)` in
`src/apai/agents/offset_gto.py`; flags `--trust-max 0.6 --trust-max-hands 1000` on
`gto_vs_bots.py` and `live_server.py` (live default 0 = off until the check passes).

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

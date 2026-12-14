# PokerNow hands in Hand2Note

Ruiqi asked (2026-12-14) to collect opponent stats with Hand2Note's HUD.
Hand2Note does not read PokerNow logs; it reads rooms it supports, and other
rooms only through a hand-history converter
([Hand2Note help](https://hand2note.freshdesk.com/support/solutions/articles/8000062778-unsupported-rooms)).
`scripts/pokernow_to_h2n.py` is that converter: PokerNow CSV log in,
PokerStars text history out, into a folder Hand2Note auto-imports.

## Use

```
python scripts/pokernow_to_h2n.py %USERPROFILE%\Downloads --out F:\项目\poker\h2n_import --hero rich --watch
```

- In Hand2Note: add `h2n_import` as an auto-import folder. For a converted
  room the HUD must be enabled for converter hand histories
  (Configurator → HUD).
- Click PokerNow's "Download Full Log" any time, also mid-game. The watcher
  converts each new or updated `poker_now_log_*.csv`, one output file per game,
  and appends only hands it has not written yet, so Hand2Note never sees a hand
  twice. The hand still being played is left for the next download.

## What the output looks like

- Plain PokerStars NLHE cash hands. Chips are written as dollars, so a 1/2
  table shows as $1/$2 (stats are in big blinds anyway).
- Hand numbers are a hash of game id and PokerNow hand id: stable across
  downloads.
- Seats are renumbered 1..n in table order; the table size is the smallest
  of 2/6/9/10 that holds the log's biggest hand.
- Names: the PokerNow name without the `@ id` part.
- Your own cards: `Dealt to <hero>` from the log's "Your hand is" lines.
  `--hero` names you; without it the parser guesses from hands where you showed.
- Shown cards with PokerStars' showdown wording ("a pair of Kings").
- Skipped and counted (same rules as `apai.data.pokernow`): bomb pots, run it
  twice, double boards, straddles, antes, missed-blind posts, dead buttons,
  chip-accounting mismatches, non-NLHE games.

## Checks

`tests/test_pokerstars_export.py` replays every converted hand with
PokerKit's own PokerStars parser and checks each player's result against
PokerNow's.

## Open questions

- Whether Hand2Note's HUD attaches to a Chrome tab at all. If not, the stats
  still work in Hand2Note's reports and popups, and showing them in our own
  overlay is the fallback (option B of the 12-14 card).
- WePoker: needs full hand records from the screen-capture thread first.

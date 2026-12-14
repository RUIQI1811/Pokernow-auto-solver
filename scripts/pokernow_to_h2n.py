"""Convert PokerNow logs to PokerStars hand histories for Hand2Note (or PT4).

Each game's hands go to <out>/pokernow_<game id>.txt. Only hands not already in
that file are appended, so downloading the same game's log again later (the
"Download Full Log" button works mid-game too) adds just the new hands.

  # once, for files or folders of logs
  python scripts/pokernow_to_h2n.py %USERPROFILE%\\Downloads --out h2n_import --hero rich

  # keep watching the Downloads folder; convert each new or updated log
  python scripts/pokernow_to_h2n.py %USERPROFILE%\\Downloads --out h2n_import --hero rich --watch

In Hand2Note add the --out folder as an auto-import folder.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from apai.data.pokerstars import append_new_hands, convert_log, game_id_of


def _logs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(p.glob("poker_now_log_*.csv"))
        elif p.suffix.lower() == ".csv":
            out.append(p)
    return out


def convert_one(log: Path, out_dir: Path, hero: str | None) -> None:
    try:
        try:
            report = convert_log(log, hero)
        except ValueError as e:  # --hero is not in this game: fall back to the log's own guess
            print(f"{log.name}: {e}; hero guessed from the log instead", flush=True)
            report = convert_log(log, None)
    except (OSError, UnicodeDecodeError) as e:
        print(f"{log.name}: skipped ({e})", flush=True)
        return
    target = out_dir / f"pokernow_{game_id_of(log)}.txt"
    added = append_new_hands(report, target)
    skipped = ", ".join(f"{n} {why}" for why, n in report.skipped.items()) or "none"
    hero_name = report.hero.split(" @ ")[0] if report.hero else "unknown (use --hero)"
    print(
        f"{log.name}: {len(report.hands)} hands, {added} new -> {target.name}; "
        f"hero {hero_name}; skipped: {skipped}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="log files or folders holding poker_now_log_*.csv")
    ap.add_argument("--out", type=Path, default=Path("h2n_import"))
    ap.add_argument("--hero", default=None, help="your PokerNow name (default: guessed from the log)")
    ap.add_argument("--watch", action="store_true", help="keep converting new or updated logs")
    ap.add_argument("--every", type=float, default=5.0, help="seconds between checks with --watch")
    args = ap.parse_args()

    seen: dict[Path, float] = {}
    while True:
        for log in _logs(args.paths):
            try:
                mtime = log.stat().st_mtime
            except OSError:
                continue
            if seen.get(log) == mtime:
                continue
            if args.watch and time.time() - mtime < 1.0:
                continue  # the browser may still be writing it
            seen[log] = mtime
            convert_one(log, args.out, args.hero)
        if not args.watch:
            break
        try:
            time.sleep(args.every)
        except KeyboardInterrupt:
            sys.exit(0)


if __name__ == "__main__":
    main()

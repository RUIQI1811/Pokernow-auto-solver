"""Live helper for a PokerNow table you opened yourself.

Opens a browser window (Playwright, your own profile folder). In that window
you open the table, pass any check, take your seat and play every action
yourself. On your turn the terminal prints what the offset-GTO benchmark
would do. Nothing is clicked unless --auto is given; then it also clicks
that action for your seat. Stop any time with Ctrl+C.

Only for private tables where every player knows about it.

  pip install -e ".[live]" && playwright install chromium
  python scripts/live_suggest.py --url https://www.pokernow.com/games/... \
      --flop-library ../flop_library
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from apai.agents.offset_gto import OffsetGtoAgent, ReadTracker
from apai.core.types import Street
from apai.live.pokernow_dom import PageExecutor, PageSource, show_on_page
from apai.live.session import LiveSession
from apai.solvers.flop_library import FlopLibrary
from apai.solvers.gtopen import GTOpenServer


class NoClicks:
    def press(self, command, legal) -> None:  # suggest-only: never clicks
        raise RuntimeError("suggest-only")


class LazyOffsetAgent:
    """Offset-GTO benchmark settings; the read is built per opponent name."""

    def __init__(self, client, flop_library, refresh: int) -> None:
        self.client, self.flop_library, self.refresh = client, flop_library, refresh
        self.agent: OffsetGtoAgent | None = None
        self.opponent: str | None = None

    def act(self, obs):
        if len(obs.players) != 2:
            raise ValueError("heads-up only for now")
        opp = obs.players[1 - obs.seat].name
        if self.agent is None or opp != self.opponent:
            self.opponent = opp
            self.agent = OffsetGtoAgent(
                self.client,
                ReadTracker(opp, refresh=self.refresh),
                trust=0.3,
                later_cards=0,
                base_iterations={Street.FLOP: 20},
                resolve_iterations={Street.FLOP: 30},
                flop_library=self.flop_library,
                name="apai",
            )
        return self.agent.act(obs)

    def observe(self, hist) -> None:
        if self.agent is not None and self.opponent in hist.players:
            self.agent.tracker.observe(hist)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--profile", type=Path, default=Path("pokernow-profile"))
    ap.add_argument("--flop-library", type=Path, default=None)
    ap.add_argument("--refresh", type=int, default=200, help="hands between read updates")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="also click the suggested action (private tables where everyone agreed only)",
    )
    ap.add_argument(
        "--auto-dryrun",
        action="store_true",
        help="like --auto but only checks that each button is on the page; clicks nothing",
    )
    ap.add_argument("--log", type=Path, default=Path("live_suggest.log"))
    args = ap.parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(message)s")

    lib = FlopLibrary(args.flop_library) if args.flop_library else None
    with GTOpenServer() as client, sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(str(args.profile), headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(args.url)
        agent = LazyOffsetAgent(client, lib, args.refresh)

        def show(text: str) -> None:
            print(text, flush=True)
            show_on_page(page, text)

        auto = args.auto or args.auto_dryrun
        mode = "auto" if auto else "suggest"
        executor = PageExecutor(page, dry_run=not args.auto) if auto else NoClicks()
        session = LiveSession(PageSource(page), executor, agent, mode=mode, show=show)
        if args.auto_dryrun and not args.auto:
            print("自动演练：只检查按钮能不能找到，不点击。结果写在日志里。")
        elif args.auto:
            print("自动模式：轮到这个座位时会自己出手。随时在这个窗口按 Ctrl+C 停止。")
        else:
            print("在打开的窗口里坐下并照常打牌；轮到你时这里会给出建议。Ctrl+C 退出。")
        last_hand = None
        while True:
            session.step()
            h = session.tracker.hand
            snap = session._last
            if snap is not None and snap.to_act != snap.my_seat:
                show_on_page(page, "")  # clear the box when it is not our turn
            if h is not None and h.over and h.hand_id != last_hand:
                last_hand = h.hand_id
                hist = session.tracker.history()
                if hist is not None:
                    agent.observe(hist)
            time.sleep(0.2)


if __name__ == "__main__":
    main()

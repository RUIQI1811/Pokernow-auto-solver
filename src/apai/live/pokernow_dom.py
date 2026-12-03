"""Read a ``TableSnapshot`` from the PokerNow game page.

``READ_JS`` runs in the page and returns a plain dict of what the screen
shows (class names and texts); ``parse_raw`` turns that dict into a
``TableSnapshot``. Keeping the two apart lets the parser be tested on
readings recorded from a real table (``tests/fixtures/pokernow_dom_snaps.json``).

Only the seat marked ``you-player`` has its cards read. Opponents' cards are
never read, even when the page shows them at showdown.

Page structure (December 2026):
- chair ``N`` is ``.table-player.table-player-N``; classes ``you-player``,
  ``decision-current`` (their turn), ``fold``, ``winner`` (hand finished);
- ``.table-player-stack`` text is the stack behind, "All In", or
  "156 +4" while a win is shown; ``.table-player-bet-value`` is the bet in
  front, or "check";
- a card is ``.card-container.card-<suit>.card-s-<rank>`` (rank T for ten);
- ``.dealer-button-ctn.dealer-position-N`` is the button;
- the blinds read like "NLH~ 1 / 2".
"""

from __future__ import annotations

import re

from apai.live.snapshot import SeatSnapshot, TableSnapshot

READ_JS = r"""
(() => {
  const t = document.querySelector('.table');
  if (!t) return null;
  const cardInfo = c => c.className;
  const players = [...document.querySelectorAll('.table-player')].map(p => {
    const you = p.classList.contains('you-player');
    return {
      cls: p.className,
      name: p.querySelector('.table-player-name-text')?.textContent ?? null,
      stack: p.querySelector('.table-player-stack')?.textContent ?? null,
      bet: p.querySelector('.table-player-bet-value')?.textContent ?? null,
      cards: you ? [...p.querySelectorAll('.card-container')].map(cardInfo) : [],
    };
  });
  return {
    players,
    board: [...document.querySelectorAll('.table-cards .card-container')].map(cardInfo),
    dealer: document.querySelector('.dealer-button-ctn')?.className ?? null,
    blinds: document.querySelector('.blind-value-ctn, .blind-value')?.textContent ?? null,
  };
})()
"""

_CHAIR = re.compile(r"\btable-player-(\d+)\b")
_DEALER = re.compile(r"\bdealer-position-(\d+)\b")
_SUIT = re.compile(r"\bcard-([shdc])\b")
_RANK = re.compile(r"\bcard-s-([2-9TJQKA])\b")
_BLINDS = re.compile(r"(\d+)\s*/\s*(\d+)")
_INT = re.compile(r"\d+")


def parse_card(cls: str) -> str | None:
    cls = cls.split("|", 1)[0]  # recorder format: "classes|text"
    s, r = _SUIT.search(cls), _RANK.search(cls)
    if not s or not r:
        return None  # face down
    return r.group(1) + s.group(1)


def _chips(text: str | None) -> int:
    if not text:
        return 0
    m = _INT.search(text)
    return int(m.group()) if m else 0  # "All In" (stack) and "check" (bet) are 0


def parse_raw(raw: dict | None) -> TableSnapshot | None:
    """``None`` when the page shows no hand we are seated in."""
    if not raw:
        return None
    seats, my_seat, to_act, hole, over = [], None, None, (), False
    for p in raw["players"]:
        m = _CHAIR.search(p["cls"])
        if not m or p.get("name") is None:
            continue  # empty chair
        chair = int(m.group(1))
        classes = set(p["cls"].split())
        if "you-player" in classes:
            my_seat = chair
            cards = tuple(c for c in (parse_card(x) for x in p.get("cards", [])) if c)
            hole = cards if len(cards) == 2 else ()
        if "decision-current" in classes:
            to_act = chair
        over = over or "winner" in classes
        stack_text = p.get("stack") or ""
        stack = 0 if "all in" in stack_text.lower() else _chips(stack_text.split("+")[0])
        seats.append(
            SeatSnapshot(
                seat=chair,
                name=p["name"],
                stack=stack,
                bet=_chips(p.get("bet")),
                folded="fold" in classes,
            )
        )
    if my_seat is None or not hole:
        return None
    dm = _DEALER.search(raw.get("dealer") or "")
    bm = _BLINDS.search(raw.get("blinds") or "")
    if not dm or not bm:
        return None
    board = tuple(c for c in (parse_card(x) for x in raw.get("board", [])) if c)
    return TableSnapshot(
        seats=tuple(seats),
        my_seat=my_seat,
        hole_cards=hole,
        board=board,
        button=int(dm.group(1)),
        small_blind=int(bm.group(1)),
        big_blind=int(bm.group(2)),
        to_act=None if over else to_act,
        hand_over=over,
    )


class PageSource:
    """``SnapshotSource`` over a Playwright page (sync API)."""

    def __init__(self, page) -> None:
        self.page = page

    def read(self) -> TableSnapshot | None:
        try:
            return parse_raw(self.page.evaluate(READ_JS))
        except Exception:  # navigation, page reload: try again next poll
            return None


SHOW_JS = r"""
(text) => {
  let box = document.getElementById('apai-suggest');
  if (!box) {
    box = document.createElement('div');
    box.id = 'apai-suggest';
    box.style.cssText = 'position:fixed;top:8px;left:8px;z-index:99999;padding:8px 12px;' +
      'background:#111c;color:#ffe066;font:bold 18px sans-serif;border-radius:6px;pointer-events:none';
    document.body.appendChild(box);
  }
  box.textContent = text;
}
"""


def show_on_page(page, text: str) -> None:
    """Write the suggestion into a small box on our own page (only this window sees it)."""
    try:
        page.evaluate(SHOW_JS, text)
    except Exception:
        pass


class PageExecutor:
    """Clicks our own seat's action buttons (auto mode only).

    Only live action buttons are used: never the "Check or Fold" style
    pre-action buttons PokerNow shows while it is someone else's turn.
    A raise opens PokerNow's bet panel; the amount (street total) is typed
    into its box and submitted with Enter. All-in uses the panel's "All In".
    """

    LIVE = ".action-buttons button.action-button:not(.suspended-action):not([disabled])"

    def __init__(self, page, timeout_ms: int = 3000, dry_run: bool = False) -> None:
        self.page = page
        self.timeout_ms = timeout_ms
        self.dry_run = dry_run  # only check that the button is there, never click
        self.log: list[str] = []

    def _button(self, text: str | None = None, css: str = ""):
        loc = self.page.locator(self.LIVE + css)
        if text is not None:
            loc = loc.filter(has_text=re.compile(rf"^\s*{re.escape(text)}\b", re.I))
        return loc.first

    def press(self, command, legal) -> None:
        if self.dry_run:
            self._dry(command)
            return
        kind = command.kind
        if kind == "check":
            self._button("Check").click(timeout=self.timeout_ms)
        elif kind == "fold":
            self._button("Fold").click(timeout=self.timeout_ms)
        elif kind == "call":
            self._button(css=".call").click(timeout=self.timeout_ms)
        elif kind == "raise":
            self._raise(command)
        else:
            raise ValueError(command)

    def _raise(self, command) -> None:
        if command.all_in and self.page.locator(self.LIVE + ".raise").count() == 0:
            # facing a bet that covers us: the call button reads "All In N"
            self._button(css=".call").click(timeout=self.timeout_ms)
            return
        self._button(css=".raise").click(timeout=self.timeout_ms)
        panel = "form:has(button.default-bet-button) "
        box = self.page.locator(panel + "input:not([type=submit]):not([type=checkbox]):visible").first
        if command.all_in:
            self.page.locator("button.default-bet-button:not([disabled])").filter(
                has_text=re.compile(r"^\s*All In\s*$", re.I)
            ).first.click(timeout=self.timeout_ms)
        else:
            box.fill(str(command.amount), timeout=self.timeout_ms)
        box.press("Enter", timeout=self.timeout_ms)

    def _dry(self, command) -> None:
        css = {
            "check": ("Check", ""),
            "fold": ("Fold", ""),
            "call": (None, ".call"),
            "raise": (None, ".raise"),
        }
        text, extra = css[command.kind]
        found = (
            self.page.locator(self.LIVE + extra)
            .filter(has_text=re.compile(rf"^\s*{re.escape(text)}\b", re.I) if text else re.compile("."))
            .count()
        )
        if command.kind == "raise" and command.all_in and not found:
            found = self.page.locator(self.LIVE + ".call").count()
        msg = f"dry-run {command}: {'found' if found else 'NOT FOUND'}"
        self.log.append(msg)
        if not found:
            raise RuntimeError(msg)

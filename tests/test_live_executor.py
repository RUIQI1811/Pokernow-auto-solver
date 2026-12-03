"""PageExecutor on a stand-in page with PokerNow's button markup (needs Playwright)."""

import os

import pytest

from apai.live.pokernow_dom import PageExecutor
from apai.live.session import Command

playwright = pytest.importorskip("playwright.sync_api")

PAGE = """
<div class="game-decisions-ctn">
 <div class="action-buttons">
  <button class="button-1 action-button with-tip check-fold suspended-action">Check or Fold</button>
  <button class="button-1 action-button call with-tip call green">Call 4</button>
  <button class="button-1 action-button with-tip raise green">Raise</button>
  <button class="button-1 action-button with-tip fold red">Fold</button>
 </div>
 <form class="raise-controller-form" style="display:none" onsubmit="window.sent=this.v.value;return false">
  <button type="button" class="button-1 default-bet-button" onclick="this.form.v.value=200">All In</button>
  <input name="v" class="value" type="number">
  <button type="button" class="button-1 action-button back">Back</button>
 </form>
</div>
<script>
 window.clicked = [];
 document.querySelectorAll('.action-buttons button').forEach(b => b.onclick = () => {
   window.clicked.push(b.textContent);
   if (b.classList.contains('raise')) document.querySelector('form').style.display = 'block';
 });
</script>
"""


@pytest.fixture()
def page():
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(executable_path=os.environ.get("APAI_CHROMIUM"))
        except Exception as e:  # no browser installed
            pytest.skip(str(e))
        p = browser.new_page()
        p.set_content(PAGE)
        yield p
        browser.close()


def test_call_and_fold_skip_preaction(page):
    ex = PageExecutor(page, timeout_ms=1000)
    ex.press(Command("call"), None)
    ex.press(Command("fold"), None)
    assert page.evaluate("window.clicked") == ["Call 4", "Fold"]


def test_raise_types_amount(page):
    PageExecutor(page, timeout_ms=1000).press(Command("raise", 14), None)
    assert page.evaluate("window.sent") == "14"


def test_all_in_uses_panel_button(page):
    PageExecutor(page, timeout_ms=1000).press(Command("raise", 200, all_in=True), None)
    assert page.evaluate("window.sent") == "200"


def test_dry_run_clicks_nothing(page):
    ex = PageExecutor(page, timeout_ms=1000, dry_run=True)
    ex.press(Command("raise", 14), None)
    with pytest.raises(RuntimeError):
        ex.press(Command("check"), None)  # no live Check button here
    assert page.evaluate("window.clicked") == []

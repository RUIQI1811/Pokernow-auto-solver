import json
import threading
import urllib.request
from pathlib import Path

from apai.core.types import Action
from apai.live.pokernow_dom import READ_JS
from apai.live.server import SuggestService, serve

ROOT = Path(__file__).parent.parent
RAW = [
    json.loads(x["s"])
    for x in json.loads((ROOT / "tests/fixtures/pokernow_dom_snaps.json").read_text(encoding="utf-8"))
]


class Checker:
    def __init__(self):
        self.seen = []
        self.histories = []

    def act(self, obs):
        self.seen.append(obs)
        return Action.check() if obs.legal.can_check else Action.call()

    def observe(self, hist):
        self.histories.append(hist)


def test_userscript_uses_the_same_reader():
    js = (ROOT / "userscripts/apai-suggest.user.js").read_text(encoding="utf-8")
    assert READ_JS.strip() in js
    assert ".click(" not in js and "dispatchEvent" not in js  # suggest-only


def test_service_replays_recording():
    agent = Checker()
    svc = SuggestService(agent)
    texts = set()
    for raw in RAW:
        svc.source.put(raw)
        svc.step()
        svc.step()  # a reading must be seen twice before acting
        texts.add(svc.current())
    assert len(agent.seen) >= 10
    assert any(t.startswith("建议：") for t in texts) and "" in texts
    assert len(agent.histories) == 5 and all(not h.hole_cards for h in agent.histories)


def test_http_roundtrip():
    svc = SuggestService(Checker(), poll_seconds=0.01)
    httpd = serve(svc, port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        port = httpd.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/state", data=json.dumps(RAW[2]).encode(), method="POST"
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert set(json.loads(r.read())) == {"text", "seated", "status"}
    finally:
        svc.stop()
        httpd.shutdown()

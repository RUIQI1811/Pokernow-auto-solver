import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from apai.agents import make_agent
from apai.agents.sharingan import SharinganAgent
from apai.core.types import ActionKind, Street
from apai.env import TableConfig
from apai.eval import run_match
from apai.solvers.sharingan import SharinganClient, SharinganError, SharinganServer


class _FakeServer:
    """Answers /v1/act with ``reply(request)`` -> (status, body) and keeps the requests."""

    def __init__(self, reply):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append(req)
                status, body = reply(req)
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _play(agent, decks=6, bots=("tag", "lag", "nit", "station", "maniac"), stack=200):
    hands = []
    others = [make_agent(b, f"{b}{j}", seed=j) for j, b in enumerate(bots)]
    cfg = TableConfig(n_players=len(bots) + 1, starting_stack=stack)
    run_match([agent, *others], cfg, decks, seed=3, on_hand=hands.append, hand_seeds=True)
    return hands


def test_requests_carry_the_public_history_and_only_our_cards():
    def always_call(req):
        return 200, {"action": {"type": "call"}, "source": "blueprint", "fallback_reason": None}

    with _FakeServer(always_call) as fake:
        agent = SharinganAgent(SharinganClient(fake.url))
        hands = {h.hand_id: h for h in _play(agent)}
    assert agent.stats["decisions"] == agent.stats["blueprint"] == len(fake.requests) > 30
    streets = set()
    for req in fake.requests:
        h = hands[req["hand_id"]]
        me = h.players.index("sharingan")
        assert (req["hero_seat"], req["button_seat"]) == (me, h.button)
        assert tuple(req["hole_cards"]) == h.hole_cards[me]
        assert req["board"] == h.board[: len(req["board"])]
        # stacks before the blinds, whatever was put in since
        assert [p["stack_start"] for p in req["players"]] == h.starting_stacks
        for sent, a in zip(req["history"], h.actions, strict=False):
            assert (sent["seat"], sent["type"], sent["street"]) == (a.seat, a.kind.value, a.street.value)
            assert sent.get("to") == (None if a.kind in (ActionKind.FOLD, ActionKind.CHECK) else a.to_amount)
        assert h.actions[len(req["history"])].seat == me
        streets.add(h.actions[len(req["history"])].street)
        others = {c for s, cards in h.hole_cards.items() if s != me for c in cards}
        assert not others & {*req["hole_cards"], *req["board"]}
    assert Street.RIVER in streets


def test_a_refused_request_checks_or_folds_and_is_counted():
    refuse = lambda req: (422, {"error": {"code": "bad_amount", "message": "x"}})  # noqa: E731
    with _FakeServer(refuse) as fake:
        agent = SharinganAgent(SharinganClient(fake.url))
        _play(agent, decks=2)
    assert agent.stats["request_error"] == agent.stats["decisions"] > 0


def test_a_dead_server_stops_the_match():
    with pytest.raises(SharinganError):
        _play(SharinganAgent(SharinganClient("http://127.0.0.1:9")), decks=1)


def test_more_than_six_players_is_refused():
    with pytest.raises(ValueError, match="at most 6"):
        _play(SharinganAgent(SharinganClient("http://127.0.0.1:9")), decks=1, bots=("tag",) * 6)


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(SharinganError, match="nope.plcp"):
        SharinganServer(tmp_path / "nope.plcp", "tiny", buckets=tmp_path, binary=__file__)


# SHARINGAN_TEST_BLUEPRINT: a file made with `pluribus train --sizing tiny` + `compact`
_BP = os.environ.get("SHARINGAN_TEST_BLUEPRINT")


@pytest.mark.skipif(not (_BP and os.environ.get("SHARINGAN_DIR")), reason="needs a built sharingan-serve")
@pytest.mark.parametrize("n,stack", [(6, 200), (3, 200), (6, 77)])
def test_real_server_accepts_every_spot(n, stack):
    sizing = os.environ.get("SHARINGAN_TEST_SIZING", "tiny")
    with SharinganServer(_BP, sizing) as client:
        a, b = (SharinganAgent(client, f"s{i}", seed=i) for i in range(2))
        others = [make_agent(x, f"{x}{j}", seed=j) for j, x in enumerate(("maniac", "lag", "station", "tag"))]
        cfg = TableConfig(n_players=n, starting_stack=stack)
        # TableConfig.strict: an illegal action raises
        run_match([a, b, *others[: n - 2]], cfg, 40, seed=1, hand_seeds=True)
    for agent in (a, b):
        assert agent.stats["decisions"] > 100
        assert agent.stats["request_error"] == 0

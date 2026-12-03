import json

from apai.live.benchmark_agent import BenchmarkAgent
from tests.test_offset_gto import _hand


def _agent(path, **kw):
    a = BenchmarkAgent(client=None, refresh=4, reads_file=path, **kw)
    a.opponent = "b"  # as if act() had seen b across the table
    return a


def test_reads_are_saved_and_picked_up_after_a_restart(tmp_path):
    path = tmp_path / "reads.json"
    a = _agent(path)
    for i in range(5):
        a.observe(_hand(i))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["b"]["hands"] == 5 and saved["b"]["version"] == 1

    b = _agent(path)
    t = b.tracker("b")
    assert (t.hands, t.version) == (5, 1)
    assert t.summary() == a.tracker("b").summary()
    b.observe(_hand(5))
    assert json.loads(path.read_text(encoding="utf-8"))["b"]["hands"] == 6


def test_other_opponents_and_unknown_names_are_kept_apart(tmp_path):
    path = tmp_path / "reads.json"
    path.write_text(json.dumps({"zed": {"hands": 7, "version": 0, "pending": {}, "cells": {}}}))
    a = _agent(path)
    a.observe(_hand(0))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["zed"]["hands"] == 7 and saved["b"]["hands"] == 1
    a.opponent = "nobody-here"
    a.observe(_hand(1))  # b's hand, but the current opponent is not in it
    assert json.loads(path.read_text(encoding="utf-8"))["b"]["hands"] == 1


def test_bad_reads_file_starts_fresh(tmp_path):
    path = tmp_path / "reads.json"
    path.write_text("{not json")
    a = _agent(path)
    assert a.tracker("b").hands == 0


def test_status_line(tmp_path):
    a = _agent(None, first_read=2)
    assert "2 手后开始针对" in a.status()
    for i in range(2):
        a.observe(_hand(i))
    assert "按 2 手的判断" in a.status() and "力度 30%" in a.status()
    ramped = _agent(None, first_read=2, trust_ramp=4)
    for i in range(2):
        ramped.observe(_hand(i))
    assert "力度 15%" in ramped.status()

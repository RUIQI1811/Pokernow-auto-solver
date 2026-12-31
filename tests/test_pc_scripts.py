"""The scripts for Ruiqi's PC, with stand-ins for Windows."""

import sys
import types
from pathlib import Path

import pytest

from apai.eval.plans import PLANS, Plan

PC = Path(__file__).parent.parent / "scripts" / "pc"


@pytest.fixture(autouse=True)
def on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(PC))


def test_status_reads_a_chinese_windows():
    import status

    table = (
        '"主机名","任务名","下次运行时间","模式","登录状态","上次运行时间","上次结果"\r\n'
        '"PC","\\apai-x-s70","N/A","正在运行","只使用交互方式","2026/12/30 20:10:00","267009"\r\n'
        '"PC","\\Other","N/A","就绪","只使用交互方式","2026/12/30 20:10:00","0"\r\n'
    )
    assert status.tasks(table) == [("apai-x-s70", "正在运行", "2026/12/30 20:10:00", "running")]
    listing = '"gto-server.exe","4120","Console","1","900,000 K"\r\n'
    ports = "  TCP    127.0.0.1:5123    0.0.0.0:0    LISTENING    4120\r\n  TCP    0.0.0.0:80    0.0.0.0:0    LISTENING    4\r\n"
    assert status.servers(listing, ports) == {4120: 5123}


@pytest.mark.parametrize(
    ("log", "says"),
    [
        ("# started\n# ALL_DONE 2026-12-31T01:00:00\n", "finished"),
        ("# ALL_DONE with failures (see above) 2026\n", "NOT finished"),
        ("# A-s70 exit STOPPED:LOW_RAM_3x\n# A-s70 start\n", "trouble: # A-s70 exit STOPPED:LOW_RAM"),
        ("", "empty"),
    ],
)
def test_only_all_done_is_finished(log, says):
    import status

    assert says in status.log_state(log)


def test_a_server_on_the_cpu_is_loud():
    import status

    assert "ON THE CPU" in status.gpu_state({"gpu": False, "gpu_note": "CUDA_ERROR_ALREADY_MAPPED"})
    assert status.gpu_state({"gpu": True}) == "on the GPU"


@pytest.mark.parametrize(
    ("plan", "seed", "runs"),
    [
        (Plan("?", (70, 80), "--trust 0.9"), 70, {"A-s70": [], "B-s70": ["--trust", "0.9"]}),
        (Plan("?", (70,), "--trust 0.9", same_decks_as="x"), 70, {"B-s70": ["--trust", "0.9"]}),
        (Plan("?", (70,), "--trust 0.9"), 900, {"A-s900": [], "B-s900": ["--trust", "0.9"]}),
    ],
)
def test_a_planned_match_plays_live_and_live_plus_the_change(monkeypatch, tmp_path, plan, seed, runs):
    import run_match

    def finished(tag, extra, folder=None): ...

    base = types.ModuleType("run_human_bots")
    base.__dict__.update(WORK=tmp_path, BASE=["--out-dir", "elsewhere"], finished=finished, main=lambda: 0)
    monkeypatch.setitem(sys.modules, "run_human_bots", base)
    monkeypatch.setitem(PLANS, "try-it", plan)
    monkeypatch.setattr(sys, "argv", ["run_match.py"])
    assert run_match.main(["try-it", f"s{seed}"]) == 0
    start = ["--opponents", ",".join(plan.bots), "--plan", "try-it", "--agent", "live"]
    end = ["--decks", "20"] if seed == 900 else []
    assert {tag: extra for tag, _, extra in base.RUNS} == {k: start + v + end for k, v in runs.items()}
    assert base.REPO == tmp_path / "try-it" and base.BASE[-1] == str(tmp_path / "experiments" / "try-it")
    with pytest.raises(SystemExit, match="not planned"):
        run_match.main(["try-it", "s50"])

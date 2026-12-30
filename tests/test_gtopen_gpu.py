import logging
import os

import apai.solvers.gtopen as gtopen
from apai.solvers.gtopen import GTOpenClient, GTOpenServer, PostflopSpot, gpu_lost


def test_gpu_lost_only_when_the_server_has_a_gpu():
    assert gpu_lost({"gpu": False, "gpu_available": True, "gpu_note": "GPU unavailable: cuda: ..."})
    assert not gpu_lost({"gpu": True, "gpu_available": True, "gpu_note": None})
    assert not gpu_lost({"gpu": False, "gpu_available": False, "gpu_note": "no CUDA device"})
    busy = 'GPU unavailable: cuda: DriverError(CUDA_ERROR_ALREADY_MAPPED, "resource already mapped")'
    assert gpu_lost({"gpu": False, "gpu_available": False, "gpu_note": busy})
    assert not gpu_lost({"state": "done"})  # older servers say nothing


class _Fake(GTOpenClient):
    def __init__(self, status):
        super().__init__()
        self.status_reply, self.calls = status, []

    def _call(self, method, path, body=None):
        self.calls.append(path)
        return {"state": "done", **self.status_reply} if path == "/api/status" else {}


def test_a_cpu_fallback_restarts_before_the_next_spot_not_after_the_solve():
    c = _Fake({"gpu": False, "gpu_available": True, "gpu_note": "GPU unavailable"})
    restarts = []
    c.on_gpu_lost = lambda: restarts.append(len(c.calls))
    spot = PostflopSpot(board="AsKd7c", range_oop="AA", range_ip="KK", starting_pot=10, effective_stack=90)
    c.build_spot(spot)
    c.solve()
    c.node([])  # the solved tree is still read: no restart yet
    assert restarts == []
    c.build_spot(spot)
    assert len(restarts) == 1


def _server(tmp_path, monkeypatch):
    """A GTOpenServer over a stand-in process; returns it and the environments it started with."""
    binary = tmp_path / "GTOpen" / "target" / "release" / "gto-server"
    binary.parent.mkdir(parents=True)
    binary.touch()
    envs = []

    class Proc:
        def __init__(self, cmd, env, **kw):
            envs.append(env)

        def poll(self):
            return 0

    monkeypatch.setattr(gtopen.subprocess, "Popen", Proc)
    monkeypatch.setattr(GTOpenClient, "version", lambda self: {})
    return GTOpenServer(binary), envs


def test_the_server_finds_gtopens_own_cuda_compiler(tmp_path, monkeypatch):
    server, envs = _server(tmp_path, monkeypatch)
    server.start()
    assert envs[-1]["PATH"] == os.environ["PATH"]  # none there: nothing to add
    nvrtc = tmp_path / "GTOpen" / ".cuda-nvrtc" / "nvidia" / "cuda_nvrtc" / "bin"
    nvrtc.mkdir(parents=True)
    server.start()
    assert envs[-1]["PATH"].split(os.pathsep)[0] == str(nvrtc)


def test_staying_on_the_cpu_after_a_restart_is_said_once(tmp_path, monkeypatch, caplog):
    server, envs = _server(tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            server.restart()
    assert len(envs) == 1  # one restart per 10 minutes
    assert [("again" in r.message) for r in caplog.records] == [False, True]

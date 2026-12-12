from apai.solvers.gtopen import GTOpenClient, PostflopSpot, gpu_lost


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

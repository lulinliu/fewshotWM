from __future__ import annotations

from wan_va.utils import sever_utils


def test_distributed_infer_bypasses_torch_dist_when_uninitialized(monkeypatch) -> None:
    calls = []

    class _DummyModel:
        def infer(self, obs):
            calls.append(obs)
            return {"ok": True, "obs": obs}

    monkeypatch.setattr(sever_utils.dist, "is_initialized", lambda: False)

    result = sever_utils.distributed_infer(_DummyModel(), {"x": 1}, local_rank=0)

    assert result == {"ok": True, "obs": {"x": 1}}
    assert calls == [{"x": 1}]


def test_run_async_server_mode_does_not_broadcast_shutdown_in_single_process(monkeypatch) -> None:
    calls = []

    class _DummyServer:
        def __init__(self, policy, host, port):
            calls.append(("server_init", host, port, policy))

        def serve_forever(self):
            calls.append(("serve_forever",))

    monkeypatch.setattr(sever_utils.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(sever_utils, "WebsocketPolicyServer", _DummyServer)
    monkeypatch.setattr(sever_utils.dist, "broadcast", lambda *args, **kwargs: calls.append(("broadcast", args, kwargs)))

    sever_utils.run_async_server_mode(model=object(), local_rank=0, host="127.0.0.1", port=29548)

    assert ("serve_forever",) in calls
    assert not any(call[0] == "broadcast" for call in calls)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity capture-scoping and tracing-safety tests for PCIe/DCP collective wrappers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import b12x.comm.pcie as pcie_mod
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.components import collectives as col_mod
from hyperflare_recipes.recipes.glm54 import dcp as glm54_dcp
from hyperflare_recipes.recipes.mistral5 import dcp as mistral5_dcp


class _ReconOwner:
    """Weak-referenceable stub matching _RECON_OWNERS WeakValueDictionary."""

    def __init__(self, *, runtime, max_superpages: int, plan):
        self.runtime = runtime
        self.max_superpages = max_superpages
        self.plan = plan


class _FakeCudaTensor:
    """Minimal concrete CUDA-like tensor descriptor for multi-ordinal CPU tests."""

    def __init__(self, shape: tuple[int, ...] = (4, 16), *, device: str = "cuda:1", dtype: torch.dtype = torch.bfloat16):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.is_meta = False


class _MultiOrdinalEnv:
    """Simulated two-GPU environment tracking active device, capture queries, and streams."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        capturing: dict[int, bool],
    ):
        self.active = ambient
        self.capturing = dict(capturing)
        self.streams = {0: SimpleNamespace(cuda_stream=0x1000, device=torch.device("cuda", 0)),
                        1: SimpleNamespace(cuda_stream=0x2000, device=torch.device("cuda", 1))}
        self.capture_query_devices: list[int] = []
        self.device_enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            prev = self.active
            self.active = idx
            self.device_enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: self.streams[self._resolve(dev)])
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", self._is_capturing)

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = torch.device(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)

    def _is_capturing(self) -> bool:
        self.capture_query_devices.append(self.active)
        return self.capturing[self.active]


@pytest.mark.parametrize(
    ("capturing", "expect_capture"),
    [
        ({0: False, 1: True}, True),   # ambient idle, target capturing -> must enter capture
        ({0: True, 1: False}, False),  # ambient capturing, target idle -> must stay eager on target
    ],
)
def test_run_sm_p2p_all_gather_scopes_capture_and_launch_both_polarities(monkeypatch, capturing, expect_capture):
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing=capturing)
    capture_events: list[tuple[int, int]] = []
    launch_devices: list[int] = []

    class _FakeRuntime:
        _capture_context_depth = 0

        @contextmanager
        def capture(self, *, stream=None, plan=None):
            capture_events.append((env.active, int(stream.cuda_stream)))
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

        def all_gather_to_dst(self, source, *, out, plan=None):
            launch_devices.append(env.active)

    src = _FakeCudaTensor((4, 16), device="cuda:1")
    out = _FakeCudaTensor((4, 16), device="cuda:1")
    col_mod._run_sm_p2p_all_gather(_FakeRuntime(), src, out=out, plan="p")

    assert env.capture_query_devices == [1]
    assert launch_devices == [1]
    assert env.active == 0
    if expect_capture:
        assert capture_events == [(1, 0x2000)]
    else:
        assert capture_events == []


@pytest.mark.parametrize(
    ("capturing", "expect_capture"),
    [
        ({0: False, 1: True}, True),
        ({0: True, 1: False}, False),
    ],
)
def test_dynamic_dcp_reconstruct_scopes_capture_and_launch_both_polarities(monkeypatch, capturing, expect_capture):
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing=capturing)
    capture_events: list[tuple[int, int]] = []
    launch_devices: list[int] = []

    class _FakeRuntime:
        _capture_context_depth = 0

        @contextmanager
        def capture(self, *, stream=None):
            capture_events.append((env.active, int(stream.cuda_stream)))
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

        def reconstruct(self, *args, **kwargs):
            launch_devices.append(env.active)

    op = col_mod.PreparedDynamicDcpReconstruct.__new__(col_mod.PreparedDynamicDcpReconstruct)
    op.runtime = _FakeRuntime()
    op.max_superpages = 8
    op.local_page_bytes = 64
    op.group_bytes = 256
    op.planar_index = False
    op.plan = "plan"
    op._accepts_stream = True

    t = _FakeCudaTensor((8, 64), device="cuda:1")
    op._execute(t, t, t, t, t)

    assert env.capture_query_devices == [1]
    assert launch_devices == [1]
    assert env.active == 0
    if expect_capture:
        assert capture_events == [(1, 0x2000)]
    else:
        assert capture_events == []


def test_glm54_dcp_head_exchange_q_ag_and_lse_rs_both_polarities(monkeypatch):
    # Polarity 1: ambient cuda:0 idle, target cuda:1 capturing -> unprepared Q_AG and LseRS fail closed;
    # prepared Q_AG enters capture on cuda:1 with cuda:1 stream.
    env_cap = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: False, 1: True})
    capture_events: list[tuple[int, int]] = []
    launch_devices: list[int] = []

    class _FakeRuntime:
        _capture_context_depth = 0

        @contextmanager
        def capture(self, *, stream=None):
            capture_events.append((env_cap.active, int(stream.cuda_stream)))
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

        def all_gather_heads(self, local_q, *, out, plan=None):
            launch_devices.append(env_cap.active)

    ex = glm54_dcp.Glm54DcpHeadExchange.__new__(glm54_dcp.Glm54DcpHeadExchange)
    ex.runtime = _FakeRuntime()
    ex.max_rows = 8
    ex._ag_plans = {}
    ex._lse_exchanges = {}
    ex._accepts_stream = True

    q = _FakeCudaTensor((4, 16, 576), device="cuda:1")
    out_q = _FakeCudaTensor((4, 64, 576), device="cuda:1")
    lse = _FakeCudaTensor((4, 16), device="cuda:1", dtype=torch.float32)

    with pytest.raises(RuntimeError, match="Q_AG rows=4 must be declared"):
        ex._run_q_ag(q, out_q)
    with pytest.raises(RuntimeError, match="LseRS rows=4 must be declared"):
        ex.lse_reduce_scatter(q, lse)
    assert env_cap.capture_query_devices == [1, 1]

    ex._ag_plans[4] = "predeclared_plan"
    ex._run_q_ag(q, out_q)
    assert capture_events == [(1, 0x2000)]
    assert launch_devices == [1]
    assert env_cap.active == 0

    # Polarity 2: ambient cuda:0 capturing, target cuda:1 idle -> lazy plan + declare_rows + launch run on cuda:1 eagerly.
    env_eager = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing={0: True, 1: False})
    plan_devices: list[int] = []
    declare_devices: list[int] = []
    lse_call_devices: list[int] = []
    eager_launch_devices: list[int] = []
    eager_captures: list[int] = []

    class _EagerRuntime:
        _capture_context_depth = 0

        @contextmanager
        def capture(self, *, stream=None):
            eager_captures.append(env_eager.active)
            yield self

        def all_gather_heads(self, local_q, *, out, plan=None):
            eager_launch_devices.append(env_eager.active)

    monkeypatch.setattr(pcie_mod, "query_from_runtime", lambda *a, **kw: "q_desc")
    monkeypatch.setattr(pcie_mod, "plan", lambda q_desc, *, runtime: plan_devices.append(env_eager.active) or "lazy_plan")

    ex2 = glm54_dcp.Glm54DcpHeadExchange.__new__(glm54_dcp.Glm54DcpHeadExchange)
    ex2.runtime = _EagerRuntime()
    ex2.max_rows = 8
    ex2._ag_plans = {}
    ex2._lse_exchanges = {}
    ex2._accepts_stream = True

    def _fake_declare_rows(rows, *, session=None, coordinator=None, natural_log=False):
        declare_devices.append(env_eager.active)
        ex2._lse_exchanges[(rows, bool(natural_log))] = lambda po, pl: (lse_call_devices.append(env_eager.active), po)[1]

    ex2.declare_rows = _fake_declare_rows  # type: ignore[method-assign]

    ex2._run_q_ag(q, out_q)
    res = ex2.lse_reduce_scatter(q, lse)
    assert res is q
    assert env_eager.capture_query_devices == [1, 1]
    assert plan_devices == [1]
    assert eager_launch_devices == [1]
    assert eager_captures == []
    assert declare_devices == [1]
    assert lse_call_devices == [1]
    assert env_eager.active == 0


@pytest.mark.parametrize(
    ("capturing", "expect_capture"),
    [
        ({0: False, 1: True}, True),
        ({0: True, 1: False}, False),
    ],
)
def test_mistral5_dcp_reconstruct_scopes_capture_and_launch_both_polarities(monkeypatch, capturing, expect_capture):
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, capturing=capturing)
    capture_events: list[tuple[int, int]] = []
    launch_devices: list[int] = []

    class _FakeRuntime:
        _capture_context_depth = 0

        @contextmanager
        def capture(self, *, stream=None):
            capture_events.append((env.active, int(stream.cuda_stream)))
            self._capture_context_depth += 1
            try:
                yield self
            finally:
                self._capture_context_depth -= 1

        def reconstruct_m5_kv(self, *args, **kwargs):
            launch_devices.append(env.active)

    handle = 987654321
    owner = _ReconOwner(runtime=_FakeRuntime(), max_superpages=8, plan="m5_plan")
    monkeypatch.setitem(mistral5_dcp._RECON_OWNERS, handle, owner)
    t = _FakeCudaTensor((8, 64), device="cuda:1")
    mistral5_dcp._m5_dcp_kv_reconstruct_op._init_fn(t, t, t, t, t, t, t, t, t, t, t, t, t, handle)

    assert env.capture_query_devices == [1]
    assert launch_devices == [1]
    assert env.active == 0
    if expect_capture:
        assert capture_events == [(1, 0x2000)]
    else:
        assert capture_events == []


def test_fake_and_functional_fake_cuda_tensors_never_enter_cuda_device_or_query_capture(monkeypatch):
    """Under FakeTensorMode / FunctionalTensor(FakeTensor), neither torch.cuda.device nor is_current_stream_capturing runs."""
    def _forbid(*_args, **_kwargs):
        raise AssertionError("CUDA device switch or stream capture query must not run on fake/functional-fake tensors")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid)

    calls: list[str] = []

    class _NoopRuntime:
        _capture_context_depth = 0

        def all_gather_to_dst(self, *args, **kwargs):
            calls.append("ag")

        def reconstruct(self, *args, **kwargs):
            calls.append("dcp_recon")

        def all_gather_heads(self, *args, **kwargs):
            calls.append("q_ag")

        def reconstruct_m5_kv(self, *args, **kwargs):
            calls.append("m5_recon")

    rt = _NoopRuntime()
    dyn_op = col_mod.PreparedDynamicDcpReconstruct.__new__(col_mod.PreparedDynamicDcpReconstruct)
    dyn_op.runtime = rt
    dyn_op.max_superpages = 4
    dyn_op.local_page_bytes = 64
    dyn_op.group_bytes = 256
    dyn_op.planar_index = False
    dyn_op.plan = "p"
    dyn_op._accepts_stream = True

    ex = glm54_dcp.Glm54DcpHeadExchange.__new__(glm54_dcp.Glm54DcpHeadExchange)
    ex.runtime = rt
    ex.max_rows = 8
    ex._ag_plans = {2: "p"}
    ex._lse_exchanges = {}
    ex._accepts_stream = True
    ex.declare_rows = lambda rows, **kw: ex._lse_exchanges.setdefault((rows, False), lambda po, pl: (calls.append("lse"), po)[1])  # type: ignore[method-assign]

    handle = 987654322
    owner = _ReconOwner(runtime=rt, max_superpages=4, plan="p")
    monkeypatch.setitem(mistral5_dcp._RECON_OWNERS, handle, owner)

    with FakeTensorMode():
        fake_t = torch.empty((2, 16), dtype=torch.bfloat16, device="cuda:1")
        with FunctionalTensorMode():
            func_fake_t = FunctionalTensor.to_functional(fake_t)
            for tensor in (fake_t, func_fake_t):
                col_mod._run_sm_p2p_all_gather(rt, tensor, out=tensor, plan="p")
                dyn_op._execute(tensor, tensor, tensor, tensor, tensor)
                ex._run_q_ag(tensor, tensor)
                ex._lse_exchanges.clear()
                ex.lse_reduce_scatter(tensor, tensor)
                mistral5_dcp._m5_dcp_kv_reconstruct_op._init_fn(
                    tensor, tensor, tensor, tensor, tensor, tensor,
                    tensor, tensor, tensor, tensor, tensor, tensor, tensor, handle,
                )

    assert calls == ["ag", "dcp_recon", "q_ag", "lse", "m5_recon"] * 2


def test_make_fx_proxy_mode_never_enters_cuda_device_or_queries_capture(monkeypatch):
    """Under make_fx proxy tracing, neither torch.cuda.device nor is_current_stream_capturing runs."""
    from torch.fx.experimental.proxy_tensor import make_fx

    def _forbid(*_args, **_kwargs):
        raise AssertionError("CUDA device switch or stream capture query must not run under make_fx")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", _forbid)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _forbid)

    calls: list[str] = []

    class _ProxyRuntime:
        _capture_context_depth = 0

        def all_gather_to_dst(self, *args, **kwargs):
            calls.append("ag")

        def reconstruct(self, *args, **kwargs):
            calls.append("dcp_recon")

        def all_gather_heads(self, *args, **kwargs):
            calls.append("q_ag")

        def reconstruct_m5_kv(self, *args, **kwargs):
            calls.append("m5_recon")

    rt = _ProxyRuntime()
    dyn_op = col_mod.PreparedDynamicDcpReconstruct.__new__(col_mod.PreparedDynamicDcpReconstruct)
    dyn_op.runtime = rt
    dyn_op.max_superpages = 4
    dyn_op.local_page_bytes = 64
    dyn_op.group_bytes = 256
    dyn_op.planar_index = False
    dyn_op.plan = "p"
    dyn_op._accepts_stream = True

    ex = glm54_dcp.Glm54DcpHeadExchange.__new__(glm54_dcp.Glm54DcpHeadExchange)
    ex.runtime = rt
    ex.max_rows = 8
    ex._ag_plans = {2: "p"}
    ex._lse_exchanges = {}
    ex._accepts_stream = True
    ex.declare_rows = lambda rows, **kw: ex._lse_exchanges.setdefault((rows, False), lambda po, pl: (calls.append("lse"), po)[1])  # type: ignore[method-assign]

    handle = 987654323
    owner = _ReconOwner(runtime=rt, max_superpages=4, plan="p")
    monkeypatch.setitem(mistral5_dcp._RECON_OWNERS, handle, owner)

    def _traced(x):
        col_mod._run_sm_p2p_all_gather(rt, x, out=x, plan="p")
        dyn_op._execute(x, x, x, x, x)
        ex._run_q_ag(x, x)
        ex.lse_reduce_scatter(x, x)
        mistral5_dcp._m5_dcp_kv_reconstruct_op._init_fn(
            x, x, x, x, x, x, x, x, x, x, x, x, x, handle,
        )
        return x

    with FakeTensorMode():
        fake_x = torch.empty((2, 16), dtype=torch.bfloat16, device="cuda:1")
        make_fx(_traced)(fake_x)

    assert calls == ["ag", "dcp_recon", "q_ag", "lse", "m5_recon"]

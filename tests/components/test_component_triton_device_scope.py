# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU two-polarity device-scoping and tracing-safety tests for Triton components."""

from __future__ import annotations

from contextlib import contextmanager
import math
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import (
    _cuda_device as cuda_dev_mod,
    candidate_rows as cand_mod,
    gdn_prefill_sm103 as gdn_mod,
    maintenance as maint_mod,
    owner_topk as topk_mod,
    probability_mask as pmask_mod,
    row_ownership as row_mod,
)

_REAL_TORCH_DEVICE = torch.device


class _FakeCudaTensor:
    """Minimal concrete CUDA-like tensor descriptor for CPU multi-ordinal tests."""

    _next_ptr = 4096

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
        *,
        device: str = "cuda:1",
        contiguous: bool = True,
        ptr: int | None = None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.is_meta = False
        self._contiguous = contiguous
        if ptr is None:
            _FakeCudaTensor._next_ptr += 4096
            self._ptr = _FakeCudaTensor._next_ptr
        else:
            self._ptr = ptr
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= max(dim, 1)
        self._stride = tuple(reversed(strides))

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        return self.numel() * self.element_size()

    def data_ptr(self) -> int:
        return self._ptr

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def copy_(self, _other):
        return self

    def fill_(self, _value):
        return self

    def float(self):
        return _FakeCudaTensor(self.shape, torch.float32, device=str(self.device), ptr=self._ptr)

    def to(self, dtype):
        return _FakeCudaTensor(self.shape, dtype, device=str(self.device), ptr=self._ptr)

    def __add__(self, _other):
        return _FakeCudaTensor(self.shape, self.dtype, device=str(self.device), ptr=self._ptr)

    def __mul__(self, _other):
        return _FakeCudaTensor(self.shape, self.dtype, device=str(self.device), ptr=self._ptr)

    def __neg__(self):
        return _FakeCudaTensor(self.shape, self.dtype, device=str(self.device), ptr=self._ptr)

    def split(self, sizes, dim: int = -1):
        axis = dim if dim >= 0 else self.ndim + dim
        out = []
        for size in sizes:
            shape = list(self.shape)
            shape[axis] = size
            out.append(_FakeCudaTensor(tuple(shape), self.dtype, device=str(self.device)))
        return tuple(out)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(shape, self.dtype, device=str(self.device), contiguous=self._contiguous, ptr=self._ptr)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            return _FakeCudaTensor(
                self.shape, shape[0], device=str(self.device), contiguous=self._contiguous, ptr=self._ptr
            )
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeCudaTensor(shape, self.dtype, device=str(self.device), contiguous=self._contiguous, ptr=self._ptr)

    def __getitem__(self, _item):
        return self


class _MultiOrdinalEnv:
    """Simulated multi-GPU environment tracking active CUDA device."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        ambient: int = 0,
        device_count: int = 2,
        fail_out_of_range: bool = False,
    ):
        self.active = ambient
        self.enters: list[int] = []

        @contextmanager
        def _fake_device(dev):
            idx = self._resolve(dev)
            if fail_out_of_range and not (0 <= idx < device_count):
                raise RuntimeError(f"CUDA error: invalid device ordinal {idx} for count={device_count}")
            prev = self.active
            self.active = idx
            self.enters.append(idx)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)

    def _resolve(self, dev) -> int:
        if dev is None:
            return self.active
        if isinstance(dev, int) and not isinstance(dev, bool):
            return dev
        parsed = dev if isinstance(dev, _REAL_TORCH_DEVICE) else _REAL_TORCH_DEVICE(dev)
        if parsed.type != "cuda":
            raise AssertionError(f"unexpected non-CUDA device: {parsed!r}")
        return self.active if parsed.index is None else int(parsed.index)


def _patch_fake_torch_allocs(monkeypatch: pytest.MonkeyPatch):
    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_empty_like = torch.empty_like

    def _fake_empty(*shape, dtype=torch.float32, device=None, **_kwargs):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if device is not None and torch.device(device).type == "cuda":
            return _FakeCudaTensor(shape, dtype, device=str(torch.device(device)))
        return orig_empty(shape, dtype=dtype, device=device)

    def _fake_zeros(*shape, dtype=torch.float32, device=None, **_kwargs):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if device is not None and torch.device(device).type == "cuda":
            return _FakeCudaTensor(shape, dtype, device=str(torch.device(device)))
        return orig_zeros(shape, dtype=dtype, device=device)

    def _fake_empty_like(tensor, *, dtype=None, device=None, **_kwargs):
        if isinstance(tensor, _FakeCudaTensor):
            return _FakeCudaTensor(
                tensor.shape,
                tensor.dtype if dtype is None else dtype,
                device=str(tensor.device if device is None else torch.device(device)),
            )
        return orig_empty_like(tensor, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "zeros", _fake_zeros)
    monkeypatch.setattr(torch, "empty_like", _fake_empty_like)


def _make_gdn_component(monkeypatch: pytest.MonkeyPatch, target_dev: str):
    _patch_fake_torch_allocs(monkeypatch)
    key_heads, value_heads, tokens, sequences = 2, 4, 8, 2
    mixed_qkv = _FakeCudaTensor((tokens, (2 * key_heads + value_heads) * 128), torch.bfloat16, device=target_dev)
    a = _FakeCudaTensor((tokens, value_heads), torch.float32, device=target_dev)
    b = _FakeCudaTensor((tokens, value_heads), torch.float32, device=target_dev)
    a_log = _FakeCudaTensor((value_heads,), torch.float32, device=target_dev)
    dt_bias = _FakeCudaTensor((value_heads,), torch.float32, device=target_dev)
    state = _FakeCudaTensor((4, value_heads, 128, 128), torch.float32, device=target_dev)
    output = _FakeCudaTensor((tokens, value_heads, 128), torch.bfloat16, device=target_dev)
    metadata = SimpleNamespace(
        query_start_loc=_FakeCudaTensor((sequences + 1,), torch.int32, device=target_dev),
        fresh=_FakeCudaTensor((sequences,), torch.bool, device=target_dev),
        final_state_indices=_FakeCudaTensor((sequences,), torch.int32, device=target_dev),
        num_seqs=_FakeCudaTensor((1,), torch.int32, device=target_dev),
    )
    fake_plan = SimpleNamespace(
        _handle=77,
        component_id="flare.sm103_gdn_prefill",
        request=lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(gdn_mod, "native_plan", lambda **kwargs: fake_plan)
    monkeypatch.setattr(gdn_mod, "declare", lambda *args, **kwargs: None)
    finalizers: list[object] = []
    monkeypatch.setattr(gdn_mod, "register_finalizer", lambda _session, fn: finalizers.append(fn))
    monkeypatch.setattr(gdn_mod.F, "softplus", lambda x, **_kwargs: x)
    monkeypatch.setattr(torch, "exp", lambda x: x)
    monkeypatch.setattr(torch, "sigmoid", lambda x: x)
    op = gdn_mod.PreparedGdnPrefill(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        state=state,
        metadata=metadata,
        output=output,
        key_heads=key_heads,
        value_heads=value_heads,
        session=SimpleNamespace(),
        name="gdn_test",
    )
    return op, mixed_qkv, a, b, metadata, finalizers


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_gdn_prefill_sm103_scopes_warmup_launch_and_chunked_run_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    warmup_devices: list[int] = []
    launch_devices: list[int] = []
    chunked_devices: list[int] = []

    monkeypatch.setattr(
        gdn_mod,
        "warmup_triton",
        lambda *args, **kwargs: warmup_devices.append(env.active) or "compiled_zero",
    )
    monkeypatch.setattr(
        gdn_mod,
        "launch_triton",
        lambda *args, **kwargs: launch_devices.append(env.active),
    )

    op, mixed_qkv, a, b, metadata, finalizers = _make_gdn_component(monkeypatch, f"cuda:{target}")
    assert warmup_devices == [target]
    assert env.active == ambient

    chunked_state = gdn_mod._ChunkedState.__new__(gdn_mod._ChunkedState)
    chunked_state.query = gdn_mod.GdnPrefillQuery(8, 2, 2, 4)
    chunked_state.kernel = lambda *args, **kwargs: chunked_devices.append(env.active)
    op.chunked = chunked_state

    # Bound __call__ path: scopes launch_triton and _ChunkedState.run.
    op()
    assert launch_devices == [target]
    assert chunked_devices == [target]
    assert env.active == ambient

    # Direct _ChunkedState.run path (also used by flare::sm103_gdn_prefill).
    chunked_state.run(op.q, op.k, op.v, op.g, op.beta, op.state, metadata.query_start_loc, op.indices, op.output)
    assert chunked_devices == [target, target]
    assert env.active == ambient

    # Functional __call__ path: scopes launch_triton before custom op.
    custom_op_calls: list[int] = []
    monkeypatch.setattr(
        torch.ops.flare,
        "sm103_gdn_prefill",
        lambda *args, **kwargs: custom_op_calls.append(env.active),
    )
    op.functional(session=SimpleNamespace())
    op._finalize_functional()
    op(mixed_qkv, a, b, metadata=metadata)
    assert launch_devices == [target, target]
    assert custom_op_calls == [ambient]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("snapshot", [True, False])
def test_maintenance_scopes_prepare_validate_and_apply_both_polarities(monkeypatch, ambient, target, snapshot):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    compile_devices: list[int] = []
    launch_devices: list[int] = []
    complete_devices: list[int] = []
    hook_devices: list[tuple[str, int]] = []

    class _FakePreparedKernel:
        def __init__(self, kernel, args, grid):
            self.kernel = kernel
            self.compiled = f"compiled_{kernel.__name__}"
            self.args = args
            self.grid = grid
            self.options = {"num_warps": 4, "enable_fp_fusion": False}

        def __call__(self):
            complete_devices.append(env.active)

    def _fake_compile_obj(kernel, args, grid):
        compile_devices.append(env.active)
        return _FakePreparedKernel(kernel, args, grid)

    monkeypatch.setattr(maint_mod, "_compile", _fake_compile_obj)
    import ignition.preparation.triton as triton_mod

    monkeypatch.setattr(
        triton_mod,
        "launch_triton",
        lambda *args, **kwargs: launch_devices.append(env.active),
    )

    dev = f"cuda:{target}"
    op = maint_mod.PreparedMaintenance.__new__(maint_mod.PreparedMaintenance)
    op.slots = 4
    op.snapshot = snapshot
    op.transfer = SimpleNamespace(
        prepare=lambda: hook_devices.append(("transfer.prepare", env.active)),
        validate=lambda: hook_devices.append(("transfer.validate", env.active)),
        apply=lambda: hook_devices.append(("transfer.apply", env.active)),
    )
    if snapshot:
        op.admission = None
    else:
        op.admission = SimpleNamespace(
            prepare=lambda: hook_devices.append(("admission.prepare", env.active)),
            validate=lambda: (
                hook_devices.append(("admission.validate", env.active))
                or _FakeCudaTensor((4,), torch.int32, device=dev)
            ),
            apply=lambda _err: hook_devices.append(("admission.apply", env.active)),
        )
    op.history = lambda: hook_devices.append(("history", env.active))
    op.requests = SimpleNamespace(generation=_FakeCudaTensor((4,), torch.int64, device=dev))
    op.stage_args = tuple(range(17))
    op.agree_args = tuple(range(6))
    op.complete_args = tuple(range(16))
    op._stage = None

    op.prepare()
    assert compile_devices == [target, target, target]
    expected_prepare_hooks = (
        [("transfer.prepare", target)]
        if snapshot
        else [("transfer.prepare", target), ("admission.prepare", target)]
    )
    assert hook_devices == expected_prepare_hooks
    assert env.active == ambient

    hook_devices.clear()
    validation, adm_err = op.validate()
    assert validation.device == torch.device(dev)
    assert adm_err.device == torch.device(dev)
    assert launch_devices == [target]
    expected_validate_hooks = (
        [("transfer.validate", target)]
        if snapshot
        else [("transfer.validate", target), ("admission.validate", target)]
    )
    assert hook_devices == expected_validate_hooks
    assert env.active == ambient

    hook_devices.clear()
    totals = _FakeCudaTensor((1, 8), torch.bfloat16, device=dev)
    op.apply(totals, admission_errors=adm_err)
    assert launch_devices == [target, target]
    assert complete_devices == [target]
    expected_apply_hooks = (
        [("history", target), ("transfer.apply", target)]
        if snapshot
        else [("transfer.apply", target), ("history", target), ("admission.apply", target)]
    )
    assert hook_devices == expected_apply_hooks
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
@pytest.mark.parametrize("with_snapshot", [False, True])
def test_probability_mask_scopes_prepare_call_and_run_disjoint_both_polarities(
    monkeypatch, ambient, target, with_snapshot
):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    prepare_devices: list[int] = []
    call_devices: list[int] = []
    launch_devices: list[int] = []

    class _FakePreparedKernel:
        def __init__(self, kernel, args, grid, options):
            self.kernel = kernel
            self.compiled = "compiled_mask"
            self.args = args
            self.grid = grid
            self.options = options

        def __call__(self):
            call_devices.append(env.active)

    def _fake_prepare(kernel, args, grid, **options):
        prepare_devices.append(env.active)
        return _FakePreparedKernel(kernel, args, grid, options)

    monkeypatch.setattr(pmask_mod, "prepare_triton", _fake_prepare)
    monkeypatch.setattr(
        pmask_mod,
        "launch_triton",
        lambda *args, **kwargs: launch_devices.append(env.active),
    )

    dev = f"cuda:{target}"
    source = _FakeCudaTensor((2, 3, 64), torch.float32, device=dev, ptr=8192)
    destination = _FakeCudaTensor((2, 3, 64), torch.float32, device=dev, ptr=8192 if with_snapshot else 65536)
    valid = _FakeCudaTensor((2,), torch.bool, device=dev)
    dummy = _FakeCudaTensor((64,), torch.float32, device=dev)

    mask = pmask_mod.PreparedProbabilityMask(
        source, destination, valid, None, dummy, limit_offset=0, outputs=(destination,)
    )
    assert (mask.snapshot is not None) is with_snapshot

    mask.prepare()
    assert prepare_devices == [target]
    assert env.active == ambient

    mask()
    assert call_devices == [target]
    assert env.active == ambient

    disjoint_src = _FakeCudaTensor((2, 3, 64), torch.float32, device=dev)
    disjoint_dst = _FakeCudaTensor((2, 3, 64), torch.float32, device=dev)
    mask.run_disjoint(disjoint_src, disjoint_dst, valid, None, dummy)
    assert launch_devices == [target]
    assert env.active == ambient


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_owner_topk_scopes_warmup_fused_and_non_fused_launches_both_polarities(monkeypatch, ambient, target):
    env = _MultiOrdinalEnv(monkeypatch, ambient=ambient)
    _patch_fake_torch_allocs(monkeypatch)
    warmup_devices: list[int] = []
    init_handle_devices: list[int] = []
    compiled_launch_devices: list[int] = []
    wrapped_launch_devices: list[tuple[object, int]] = []

    class _FakeCompiledKernel:
        def _init_handles(self):
            init_handle_devices.append(env.active)

        def __getitem__(self, _grid):
            def _run(*_args, **_kwargs):
                compiled_launch_devices.append(env.active)

            return _run

    import ignition.preparation.triton as triton_mod

    monkeypatch.setattr(
        triton_mod,
        "warmup_triton",
        lambda *args, **kwargs: warmup_devices.append(env.active) or _FakeCompiledKernel(),
    )

    def _fake_wrap_triton(kernel):
        class _Launcher:
            def __getitem__(self, _grid):
                def _run(*_args, **_kwargs):
                    wrapped_launch_devices.append((kernel, env.active))

                return _run

        return _Launcher()

    monkeypatch.setattr(topk_mod.torch.library, "wrap_triton", _fake_wrap_triton)

    dev = f"cuda:{target}"
    op = topk_mod.PreparedOwnerTopK.__new__(topk_mod.PreparedOwnerTopK)
    op._device = torch.device(dev)
    op.rows = 4
    op.owner_rows = 2
    op.world = 2
    op.local_topk = 4
    op.width = 8
    op.topk = 4
    op._has_counts = False
    op._encode_bf16 = False
    op.use_fused = True
    op.group_records = 0
    op._cutoff_last = False
    op._compiled_fused = None

    # 1. _warmup_fused_triton scopes both warmup_triton and _init_handles().
    op._warmup_fused_triton()
    assert warmup_devices == [target]
    assert init_handle_devices == [target]
    assert env.active == ambient

    # 2. owner_topk_fused concrete compiled fast path and eager wrap_triton path.
    indices = _FakeCudaTensor((2, 8), torch.int32, device=dev)
    scores = _FakeCudaTensor((2, 8), torch.float32, device=dev)
    active = _FakeCudaTensor((4,), torch.bool, device=dev)
    rank = _FakeCudaTensor((1,), torch.int64, device=dev)
    out = _FakeCudaTensor((2, 4), torch.int32, device=dev)

    topk_mod.owner_topk_fused(
        indices,
        scores,
        None,
        active,
        rank,
        out,
        rows=4,
        owner_rows=2,
        world=2,
        local_topk=4,
        topk=4,
        encode_bf16=False,
        compiled=op._compiled_fused,
    )
    assert compiled_launch_devices == [target]
    assert env.active == ambient

    topk_mod.owner_topk_fused(
        indices,
        scores,
        None,
        active,
        rank,
        out,
        rows=4,
        owner_rows=2,
        world=2,
        local_topk=4,
        topk=4,
        encode_bf16=False,
        compiled=None,
    )
    assert wrapped_launch_devices == [(topk_mod._fused_owner_topk_kernel, target)]
    assert env.active == ambient

    # 3. PreparedOwnerTopK.__call__ non-fused and fused broadcast paths with real
    # PreparedCandidateRows and PreparedOwnedRowBroadcast callees.
    op.rank = rank
    op.active = active
    op.output = _FakeCudaTensor((4, 4), torch.int32, device=dev)
    op.packed = _FakeCudaTensor((2, 8, 2), torch.float32, device=dev)
    op.owner_active = _FakeCudaTensor((2,), torch.bool, device=dev)
    op.selected_ids = _FakeCudaTensor((2, 4), torch.int32, device=dev)

    real_candidates = cand_mod.PreparedCandidateRows.__new__(cand_mod.PreparedCandidateRows)
    real_candidates.packed = op.packed
    real_candidates.active = op.owner_active
    real_candidates.values = _FakeCudaTensor((2, 8), torch.float32, device=dev)
    real_candidates.indices = _FakeCudaTensor((2, 8), torch.int32, device=dev)
    real_candidates.lengths = _FakeCudaTensor((2,), torch.int32, device=dev)
    real_candidates.counts = _FakeCudaTensor((2, 1), torch.int32, device=dev)
    real_candidates.exceptional = _FakeCudaTensor((2, 1), torch.int32, device=dev)
    real_candidates.rows, real_candidates.width, real_candidates.tiles, real_candidates.topk = 2, 8, 1, 4

    real_broadcast = row_mod.PreparedOwnedRowBroadcast.__new__(row_mod.PreparedOwnedRowBroadcast)
    real_broadcast.source = op.selected_ids
    real_broadcast.output = op.output
    real_broadcast.rank = rank
    real_broadcast.rows, real_broadcast.owner_rows, real_broadcast.row_bytes = 4, 2, 16
    real_broadcast.send = _FakeCudaTensor((4, 16), torch.bfloat16, device=dev)
    real_broadcast.received = _FakeCudaTensor((4, 16), torch.bfloat16, device=dev)
    real_broadcast.output_layout = ((4, 4), torch.int32)
    real_broadcast.reduction = lambda _send: real_broadcast.received

    op.candidates = real_candidates
    op.fold = lambda *args, **kwargs: None
    op.allgather = None
    op.broadcast = real_broadcast

    local_idx = _FakeCudaTensor((4, 4), torch.int32, device=dev)
    local_sc = _FakeCudaTensor((4, 4), torch.float32, device=dev)

    class _TransportUncounted:
        local_indices = local_idx
        local_scores = local_sc
        counts = None
        local_counts = None

        def __call__(self, *_args, **_kwargs):
            return indices, scores

    # 3a. Fused + broadcast path exercises _fused_owner_topk_kernel and _decode_owned_rows.
    op.use_fused = True
    op._encode_bf16 = True
    op._compiled_fused = None
    op.transport = _TransportUncounted()
    wrapped_launch_devices.clear()
    op()
    assert wrapped_launch_devices == [
        (topk_mod._fused_owner_topk_kernel, target),
        (row_mod._decode_owned_rows, target),
    ]
    assert env.active == ambient

    # 3b. Non-fused uncounted path exercises _owner_candidates, _count, _unpack,
    # _encode_owned_rows, and _decode_owned_rows.
    op.use_fused = False
    wrapped_launch_devices.clear()
    op()
    assert wrapped_launch_devices == [
        (topk_mod._owner_candidates, target),
        (cand_mod._count, target),
        (cand_mod._unpack, target),
        (row_mod._encode_owned_rows, target),
        (row_mod._decode_owned_rows, target),
    ]
    assert env.active == ambient

    # 3c. Non-fused counted path exercises _owner_candidates_counted + real callees.
    peer_counts = _FakeCudaTensor((2, 2), torch.int32, device=dev)
    monkeypatch.setattr(topk_mod, "_candidate_transport_counts", lambda *_args: None)

    class _TransportCounted:
        local_indices = local_idx
        local_scores = local_sc
        counts = peer_counts
        local_counts = _FakeCudaTensor((4,), torch.int32, device=dev)

        def __call__(self, *_args, **_kwargs):
            return indices, scores, peer_counts

    op.transport = _TransportCounted()
    wrapped_launch_devices.clear()
    op()
    assert wrapped_launch_devices == [
        (topk_mod._owner_candidates_counted, target),
        (cand_mod._count, target),
        (cand_mod._unpack, target),
        (row_mod._encode_owned_rows, target),
        (row_mod._decode_owned_rows, target),
    ]
    assert env.active == ambient


def test_component_triton_helpers_out_of_range_ordinal_on_single_gpu_host(monkeypatch):
    """Out-of-range cuda:1 operands on a 1-GPU host degrade to nullcontext without invalid ordinal crash."""
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, device_count=1, fail_out_of_range=True)
    _patch_fake_torch_allocs(monkeypatch)

    monkeypatch.setattr(pmask_mod, "prepare_triton", lambda kernel, args, grid, **opts: SimpleNamespace(
        kernel=kernel, compiled="c", args=args, grid=grid, options=opts,
    ))
    monkeypatch.setattr(pmask_mod, "launch_triton", lambda *args, **kwargs: None)
    src = _FakeCudaTensor((2, 2, 32), torch.float32, device="cuda:1")
    dst = _FakeCudaTensor((2, 2, 32), torch.float32, device="cuda:1")
    valid = _FakeCudaTensor((2,), torch.bool, device="cuda:1")
    dummy = _FakeCudaTensor((32,), torch.float32, device="cuda:1")
    mask = pmask_mod.PreparedProbabilityMask(src, dst, valid, None, dummy, limit_offset=0, outputs=(dst,))
    mask.prepare()
    mask.run_disjoint(src, dst, valid, None, dummy)
    assert env.enters == []


def test_cuda_device_context_tolerates_monkeypatched_torch_device_callable(monkeypatch):
    """cuda_device_context uses the real torch.device type even if a test patches torch.device."""
    env = _MultiOrdinalEnv(monkeypatch, ambient=0, device_count=2)
    monkeypatch.setattr(torch, "device", lambda _arg: SimpleNamespace(type="cuda"))
    with cuda_dev_mod.cuda_device_context(SimpleNamespace(type="cuda")):
        assert env.active == 0
    assert env.enters == []
    with cuda_dev_mod.cuda_device_context("cuda:1"):
        assert env.active == 1
    assert env.enters == [1]
    assert env.active == 0


def test_component_triton_helpers_fake_functional_and_make_fx_never_enter_cuda_device(monkeypatch):
    """FakeTensorMode, FunctionalTensor(FakeTensor), and make_fx never enter torch.cuda.device."""
    enters: list[object] = []

    @contextmanager
    def _forbid(dev):
        enters.append(dev)
        raise AssertionError(f"torch.cuda.device({dev!r}) must not be entered during fake or proxy tracing")
        yield

    # Force _has_cuda_device=True so any missed fake/proxy guard immediately hits _forbid,
    # without altering torch.cuda.is_available() (which FakeTensorMode.copy_ queries on CPU hosts).
    monkeypatch.setattr(cuda_dev_mod, "_has_cuda_device", lambda _idx: True)
    monkeypatch.setattr(torch.cuda, "device", _forbid)

    class _NoopWrap:
        def __getitem__(self, _grid):
            return lambda *_args, **_kwargs: None

    monkeypatch.setattr(torch.library, "wrap_triton", lambda _kernel: _NoopWrap())
    monkeypatch.setattr(gdn_mod, "launch_triton", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pmask_mod, "launch_triton", lambda *_args, **_kwargs: None)
    import ignition.preparation.triton as triton_mod

    monkeypatch.setattr(triton_mod, "launch_triton", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.ops.flare, "sm103_gdn_prefill", lambda *_args, **_kwargs: None)

    # Use cuda:0 so FakeTensor indexing/dispatch stays valid on physical 1-GPU CUDA hosts.
    dev = "cuda:0"
    with FakeTensorMode():
        # 1. PreparedGdnPrefill functional + _ChunkedState.run under FakeTensorMode.
        q = torch.empty((4, 2, 128), dtype=torch.bfloat16, device=dev)
        k = torch.empty((4, 2, 128), dtype=torch.bfloat16, device=dev)
        v = torch.empty((4, 4, 128), dtype=torch.bfloat16, device=dev)
        g = torch.empty((4, 4), dtype=torch.float32, device=dev)
        beta = torch.empty((4, 4), dtype=torch.float32, device=dev)
        state = torch.empty((2, 4, 128, 128), dtype=torch.float32, device=dev)
        cu = torch.empty((2,), dtype=torch.int32, device=dev)
        idx = torch.empty((1,), dtype=torch.int32, device=dev)
        out = torch.empty((4, 4, 128), dtype=torch.bfloat16, device=dev)
        chunked = gdn_mod._ChunkedState.__new__(gdn_mod._ChunkedState)
        chunked.query = gdn_mod.GdnPrefillQuery(4, 1, 2, 4)
        chunked.kernel = lambda *_args, **_kwargs: None
        chunked.run(q, k, v, g, beta, state, cu, idx, out)

        gdn_op = gdn_mod.PreparedGdnPrefill.__new__(gdn_mod.PreparedGdnPrefill)
        gdn_op._functional_requested = True
        gdn_op._functional_ready = True
        gdn_op.key_heads = 2
        gdn_op.value_heads = 4
        gdn_op.dt_bias = torch.empty((4,), dtype=torch.float32, device=dev)
        gdn_op.A_log = torch.empty((4,), dtype=torch.float32, device=dev)
        gdn_op.state = state
        gdn_op.output_shape = (4, 4, 128)
        gdn_op.zero_compiled = "c"
        gdn_op.zero_grid = (1, 4, 1)
        gdn_op.plan = SimpleNamespace(_handle=1)
        gdn_meta = SimpleNamespace(
            query_start_loc=cu,
            fresh=torch.empty((1,), dtype=torch.bool, device=dev),
            final_state_indices=idx,
            num_seqs=torch.empty((1,), dtype=torch.int32, device=dev),
        )
        gdn_op(
            torch.empty((4, 8 * 128), dtype=torch.bfloat16, device=dev),
            torch.empty((4, 4), dtype=torch.float32, device=dev),
            torch.empty((4, 4), dtype=torch.float32, device=dev),
            metadata=gdn_meta,
        )

        # 2. PreparedProbabilityMask __call__ + run_disjoint under FakeTensorMode.
        src = torch.empty((2, 2, 32), dtype=torch.float32, device=dev)
        dst = torch.empty((2, 2, 32), dtype=torch.float32, device=dev)
        valid = torch.empty((2,), dtype=torch.bool, device=dev)
        dummy = torch.empty((32,), dtype=torch.float32, device=dev)
        mask = pmask_mod.PreparedProbabilityMask.__new__(pmask_mod.PreparedProbabilityMask)
        mask.source, mask.destination, mask.valid, mask.limits, mask.dummy = src, dst, valid, None, dummy
        mask.snapshot = None
        mask.prepared = True

        class _NoopPreparedMaskKernel:
            kernel = pmask_mod._mask_probabilities
            compiled = "c"
            args = ()
            grid = (4, 1, 1)
            options = {}

            def __call__(self):
                return None

        mask.kernel = _NoopPreparedMaskKernel()
        mask()
        mask.run_disjoint(src, dst, valid, None, dummy)

        # 3. PreparedMaintenance validate + apply under FakeTensorMode.
        maint = maint_mod.PreparedMaintenance.__new__(maint_mod.PreparedMaintenance)
        maint.slots = 4
        maint.snapshot = True
        maint.admission = None
        maint.transfer = SimpleNamespace(validate=lambda: None, apply=lambda: None)
        maint.history = lambda: None
        maint.requests = SimpleNamespace(generation=torch.empty((4,), dtype=torch.int64, device=dev))
        maint._stage = SimpleNamespace(kernel=maint_mod._stage, compiled="c", args=tuple(range(17)), grid=(4, 1, 1), options={})
        maint._agree = SimpleNamespace(kernel=maint_mod._agree, compiled="c", args=tuple(range(6)), grid=(1, 1, 1), options={})
        maint._complete = lambda: None
        totals, adm_err = maint.validate()
        maint.apply(totals, admission_errors=adm_err)

        # 4. owner_topk_fused, PreparedCandidateRows, and PreparedOwnedRowBroadcast under
        # FakeTensorMode and FunctionalTensor(FakeTensor).
        ot_idx = torch.empty((2, 8), dtype=torch.int32, device=dev)
        ot_sc = torch.empty((2, 8), dtype=torch.float32, device=dev)
        ot_act = torch.empty((4,), dtype=torch.bool, device=dev)
        ot_rank = torch.empty((1,), dtype=torch.int64, device=dev)
        ot_out = torch.empty((2, 4), dtype=torch.int32, device=dev)
        topk_mod.owner_topk_fused(
            ot_idx, ot_sc, None, ot_act, ot_rank, ot_out,
            rows=4, owner_rows=2, world=2, local_topk=4, topk=4, encode_bf16=False,
        )
        cand = cand_mod.PreparedCandidateRows.__new__(cand_mod.PreparedCandidateRows)
        cand.packed = torch.empty((2, 8, 2), dtype=torch.float32, device=dev)
        cand.active = torch.empty((2,), dtype=torch.bool, device=dev)
        cand.values = torch.empty((2, 8), dtype=torch.float32, device=dev)
        cand.indices = torch.empty((2, 8), dtype=torch.int32, device=dev)
        cand.lengths = torch.empty((2,), dtype=torch.int32, device=dev)
        cand.counts = torch.empty((2, 1), dtype=torch.int32, device=dev)
        cand.exceptional = torch.empty((2, 1), dtype=torch.int32, device=dev)
        cand.rows, cand.width, cand.tiles, cand.topk = 2, 8, 1, 4
        cand()

        bcast = row_mod.PreparedOwnedRowBroadcast.__new__(row_mod.PreparedOwnedRowBroadcast)
        bcast.source = ot_out
        bcast.output = torch.empty((4, 4), dtype=torch.int32, device=dev)
        bcast.rank = ot_rank
        bcast.rows, bcast.owner_rows, bcast.row_bytes = 4, 2, 16
        bcast.send = torch.empty((4, 16), dtype=torch.bfloat16, device=dev)
        bcast.received = torch.empty((4, 16), dtype=torch.bfloat16, device=dev)
        bcast.output_layout = ((4, 4), torch.int32)
        bcast.reduction = lambda send: send
        bcast()

        with FunctionalTensorMode():
            f_idx = FunctionalTensor.to_functional(ot_idx)
            f_sc = FunctionalTensor.to_functional(ot_sc)
            f_act = FunctionalTensor.to_functional(ot_act)
            f_rank = FunctionalTensor.to_functional(ot_rank)
            f_out = FunctionalTensor.to_functional(ot_out)
            topk_mod.owner_topk_fused(
                f_idx, f_sc, None, f_act, f_rank, f_out,
                rows=4, owner_rows=2, world=2, local_topk=4, topk=4, encode_bf16=False,
            )

        # 5. make_fx tracing across all component launch paths.
        def _trace_fn(
            m_qkv, m_a, m_b, m_src, m_dst, m_val, m_dum, m_tot, m_adm, t_idx, t_sc, t_act, t_rk, t_out, t_pk, t_oa,
        ):
            gdn_out = gdn_op(m_qkv, m_a, m_b, metadata=gdn_meta)
            mask()
            mask.run_disjoint(m_src, m_dst, m_val, None, m_dum)
            maint.apply(m_tot, admission_errors=m_adm)
            topk_mod.owner_topk_fused(
                t_idx, t_sc, None, t_act, t_rk, t_out,
                rows=4, owner_rows=2, world=2, local_topk=4, topk=4, encode_bf16=False,
            )
            c_vals, _, _ = cand(t_pk, t_oa)
            b_out = bcast(t_out)
            return gdn_out.sum() + m_qkv.sum() + m_a.sum() + m_b.sum() + c_vals.sum() + b_out.sum()

        gm = make_fx(_trace_fn)(
            torch.empty((4, 8 * 128), dtype=torch.bfloat16, device=dev),
            torch.empty((4, 4), dtype=torch.float32, device=dev),
            torch.empty((4, 4), dtype=torch.float32, device=dev),
            src,
            dst,
            valid,
            dummy,
            totals,
            adm_err,
            ot_idx,
            ot_sc,
            ot_act,
            ot_rank,
            ot_out,
            cand.packed,
            cand.active,
        )
        assert gm is not None

    assert enters == []

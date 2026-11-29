# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for SM103 NVFP4-CSF MoE accumulation, selective staging, and struct contracts."""

from contextlib import contextmanager
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import sm103_mover_kernel, sm103_nvfp4_csf_moe as csf_moe
from hyperflare_recipes.components.sm103_expert_mover import QUEUE_HEADER_BYTES


REPO_ROOT = Path(__file__).resolve().parents[2]
MOVER_CU = REPO_ROOT / "hyperflare_recipes/components/sm103_mover_kernel/mover_kernels.cu"
CSF_CU = REPO_ROOT / "hyperflare_recipes/components/sm103_nvfp4_csf_kernel/nvfp4_csf_kernels.cu"


class _FakeStream:
    def __init__(self, name: str, trace: list[tuple]):
        self.name = name
        self.trace = trace

    def wait_stream(self, other: "_FakeStream") -> None:
        self.trace.append(("wait_stream", self.name, other.name))


class _FakeCsfExt:
    def __init__(self, trace: list[tuple], active_stream: list[_FakeStream]):
        self.trace = trace
        self.active_stream = active_stream

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self.trace.append((name, self.active_stream[0].name, args, kwargs))

        return _record


class _FakeMoverExt:
    def __init__(self, trace: list[tuple], active_stream: list[_FakeStream]):
        self.trace = trace
        self.active_stream = active_stream

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self.trace.append((name, self.active_stream[0].name, args, kwargs))

        return _record


def _aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    raw = torch.empty((int(torch.tensor(shape).prod().item()) * torch.empty((), dtype=dtype).element_size() + 64,), dtype=torch.uint8)
    offset = (-raw.data_ptr()) % 64
    byte_count = int(torch.tensor(shape).prod().item()) * torch.empty((), dtype=dtype).element_size()
    return raw[offset : offset + byte_count].view(dtype).view(shape)


def _setup_fake_moe(
    monkeypatch,
    *,
    num_tokens: int = 8,
    num_experts: int = 16,
    hbm_slots: int = 10,
    cold_local_experts: int = 6,
    hidden_size: int = 256,
    intermediate_size: int = 128,
    top_k: int = 4,
    num_buffers: int = 1,
    max_staged_rows: int = 6,
):
    trace: list[tuple] = []
    main_stream = _FakeStream("main", trace)
    cold_stream = _FakeStream("cold", trace)
    shared_stream = _FakeStream("shared", trace)
    active_stream = [main_stream]

    created_streams = [cold_stream, shared_stream]

    def _make_stream(*, device=None):
        del device
        return created_streams.pop(0)

    @contextmanager
    def _stream_ctx(stream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    class _FakeRunner:
        def __init__(self, *, num_local_experts: int, **kwargs):
            del kwargs
            self.num_local_experts = num_local_experts

        def run(self, x_fp4, x_sf, ids, weights, w13, w13_scale, w2, w2_scale, o1, o1g, o2, gate_alpha, output, *, gate_beta=None):
            del x_fp4, x_sf, ids, weights, w13, w13_scale, w2, w2_scale, o1, o1g, o2, gate_alpha, gate_beta
            tag = "hbm_runner" if self.num_local_experts == hbm_slots else "cold_runner"
            trace.append((tag, active_stream[0].name, output))
            return output

    fake_csf_ext = _FakeCsfExt(trace, active_stream)
    fake_mover_ext = _FakeMoverExt(trace, active_stream)

    monkeypatch.setattr(torch.cuda, "Stream", _make_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(csf_moe, "prepare_csf_kernels", lambda cache: fake_csf_ext)
    monkeypatch.setattr(sm103_mover_kernel, "prepare", lambda cache: fake_mover_ext)
    monkeypatch.setattr(csf_moe, "PreparedTrtllmTierRunner", _FakeRunner)
    monkeypatch.setattr(
        csf_moe,
        "_fp4_quantizer",
        lambda: SimpleNamespace(
            fp4_quantize=lambda *args: trace.append(("fp4_quantize", active_stream[0].name))
        ),
    )

    device = torch.device("cpu")
    scale_scratch = csf_moe.Nvfp4CsfSharedScaleScratch.allocate(
        num_experts, hbm_slots, hidden_size, intermediate_size, device, num_host_experts=num_experts
    )
    queue_header = torch.zeros((QUEUE_HEADER_BYTES,), dtype=torch.uint8, device=device)
    moe = csf_moe.PreparedSm103Nvfp4CsfMoE(
        num_tokens=num_tokens,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        scaling_factor=1.0,
        scale_scratch=scale_scratch,
        kernel_cache=Path("/tmp"),
        device=device,
        queue_header=queue_header,
        cold_local_experts=cold_local_experts,
    )
    moe.x_fp4 = _aligned_tensor((num_tokens, hidden_size // 2), torch.uint8)
    sf_rows = (num_tokens + 15) // 16 * 16
    moe.x_sf_raw = _aligned_tensor((sf_rows, hidden_size // 16), torch.uint8)

    stager = csf_moe.Nvfp4CsfPrefillStager(
        num_host_experts=num_experts,
        max_staged_rows=max_staged_rows,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        max_csf_row_bytes=256,
        kernel_cache=Path("/tmp"),
        device=device,
        num_buffers=num_buffers,
        gate_alpha_val=4.0,
        gate_beta_val=25.0,
    )
    host_tier = SimpleNamespace(
        live_slot_map=torch.zeros((num_experts,), dtype=torch.int32),
        layer_epoch=torch.zeros((1,), dtype=torch.int32),
        w13_device=torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_device=torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        csf_device=torch.empty((num_experts, 256), dtype=torch.uint8),
    )
    layer = csf_moe.Nvfp4CsfLayerWeights(
        layer_idx=3,
        num_experts=num_experts,
        hbm_slots=hbm_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w13_hbm=torch.empty((hbm_slots, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
        w2_hbm=torch.empty((hbm_slots, hidden_size, intermediate_size // 2), dtype=torch.uint8),
        scalars_hbm=torch.empty((hbm_slots, 4), dtype=torch.float32),
        cold_o1=torch.ones((num_experts,), dtype=torch.float32),
        cold_o1g=torch.ones((num_experts,), dtype=torch.float32),
        cold_o2=torch.ones((num_experts,), dtype=torch.float32),
        gate_alpha_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_alpha_cold=torch.ones((num_experts,), dtype=torch.float32),
        gate_beta_hbm=torch.ones((hbm_slots,), dtype=torch.float32),
        gate_beta_cold=torch.ones((num_experts,), dtype=torch.float32),
        input_global_scale=torch.ones((1,), dtype=torch.float32),
        csf_hbm=torch.empty((hbm_slots, 256), dtype=torch.uint8),
        csf_row_bytes=256,
        host_tier=host_tier,
    )
    x_bf16 = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    out = _aligned_tensor((num_tokens, hidden_size), torch.bfloat16)
    router_logits = torch.zeros((num_tokens, num_experts), dtype=torch.float32)
    correction_bias = torch.zeros((num_experts,), dtype=torch.float32)
    return trace, moe, stager, layer, x_bf16, router_logits, correction_bias, out


def test_cuda_struct_parity_pdl_and_rcu_guards():
    mover_src = MOVER_CU.read_text()
    csf_src = CSF_CU.read_text()

    assert re.search(r"static_assert\(sizeof\(StageRequest\)\s*==\s*64", mover_src)
    assert re.search(r"static_assert\(sizeof\(StageRequestMirror\)\s*==\s*64", csf_src)
    assert re.search(r"static_assert\(sizeof\(MoverQueueHeader\)\s*==\s*139712", mover_src)
    assert re.search(r"static_assert\(sizeof\(MoverQueueHeaderMirror\)\s*==\s*139712", csf_src)

    for field, expected_off in (
        ("staged_mask", 32),
        ("min_cold", 44),
        ("req_seq", 48),
        ("done_seq", 52),
        ("staged_count", 56),
        ("max_staged_rows", 60),
    ):
        assert f"offsetof(StageRequest, {field}) == {expected_off}" in mover_src
        assert f"offsetof(StageRequestMirror, {field}) == {expected_off}" in csf_src

    for field, expected_off in (
        ("worker_running", 80),
        ("stage_req_seq", 84),
        ("stage_head_seq", 88),
        ("stage_in_flight", 92),
        ("stage_slots", 128),
        ("stage_cold_rows", 384),
        ("predict_ring", 4544),
    ):
        assert f"offsetof(MoverQueueHeader, {field}) == {expected_off}" in mover_src
        assert f"offsetof(MoverQueueHeaderMirror, {field}) == {expected_off}" in csf_src

    for sym in (
        "launch_accum_cold_bf16",
        "launch_selective_cold_prepare",
        "launch_selective_cold_fallback_copy",
    ):
        assert f'm.def("{sym}"' in csf_src
    assert 'm.def("launch_selective_stage_request"' in mover_src
    assert 'pybind11::arg("selective_stage") = false' in csf_src

    # Verify launch_layer_exit does not enable PDL so layer_epoch increments only after all tier reads retire.
    exit_match = re.search(r"void launch_layer_exit\([^)]*\)\s*\{[^}]*\}", csf_src)
    assert exit_match is not None
    assert "ProgrammaticStreamSerialization" not in exit_match.group(0)
    assert "sm103_layer_exit_kernel<<<" in exit_match.group(0)

    # Verify launch_accum_cold_bf16 enables PDL and skips memory traffic when cold_active_count <= 0.
    accum_match = re.search(r"void launch_accum_cold_bf16\([^)]*\)\s*\{.*?\n\}", csf_src, re.S)
    assert accum_match is not None
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in accum_match.group(0)
    assert "if (*cold_active_count <= 0)" in csf_src

    # Verify wrap-safe non-zero stage sequence progression and 1-to-1 selective slot alignment.
    assert "advance_stage_seq(" in mover_src
    assert "alloc_stage_seq(&hdr->stage_req_seq)" in mover_src
    assert "hdr->stage_cold_rows[i] =" in mover_src
    assert "cold_count = copy_limit;" in mover_src
    assert "dst_slots[i] = valid_e ? static_cast<int32_t>(i) : -1;" in csf_src
    assert "const uint32_t e = ~static_cast<uint32_t>(raw_id);" in csf_src
    assert len(re.findall(r"const uint32_t rec_key = 0x7FFFFFFFu - idle;", mover_src)) == 3


def test_forward_layer_zero_cold_miss_direct_out_and_shared_path(monkeypatch):
    trace, moe, _, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(monkeypatch)

    moe.forward_layer(x_bf16, router_logits, correction_bias, layer, None, out)
    names = [entry[0] for entry in trace]
    hbm_runs = [entry for entry in trace if entry[0] == "hbm_runner"]
    assert len(hbm_runs) == 1 and hbm_runs[0][2] is out
    assert "launch_add2_bf16" not in names and "launch_add3_bf16" not in names
    wait_idx = trace.index(("wait_stream", "main", "cold"))
    exit_idx = names.index("launch_layer_exit")
    accum_idx = names.index("launch_accum_cold_bf16")
    assert wait_idx < exit_idx < accum_idx
    assert trace[accum_idx][2] == (out, moe.cold_out, moe.cold_active_count)

    trace.clear()
    shared_out = torch.zeros_like(out)
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        lambda x: shared_out,
        out,
    )
    names = [entry[0] for entry in trace]
    hbm_runs = [entry for entry in trace if entry[0] == "hbm_runner"]
    assert len(hbm_runs) == 1 and hbm_runs[0][2] is moe.hbm_out
    assert "launch_accum_cold_bf16" not in names
    add3_idx = names.index("launch_add3_bf16")
    assert trace[add3_idx][2] == (moe.hbm_out, moe.cold_out, shared_out, out)


def test_forward_layer_pingpong_and_selective_staging_contracts(monkeypatch):
    # Ping-pong mode (selective_stage=False) waits before routing and passes staged_mask.
    trace, moe, stager, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(
        monkeypatch, num_buffers=2, max_staged_rows=6
    )
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        None,
        out,
        prefill_stager=stager,
        stage_buf_idx=3,
        wait_stage=True,
        selective_stage=False,
    )
    names = [entry[0] for entry in trace]
    assert names.index("launch_wait_stage_complete") < names.index("launch_glm_route_split")
    route_entry = trace[names.index("launch_glm_route_split")]
    assert route_entry[2][18] is None
    assert route_entry[2][26] is stager.staged_mask[1]
    assert route_entry[2][32] is False
    assert "launch_selective_stage_request" not in names
    assert "launch_selective_cold_prepare" not in names

    # Selective mode (selective_stage=True, num_buffers=1) overlaps staging on cold_stream with HBM MoE.
    trace2, moe2, stager2, layer2, x_bf16_2, logits2, bias2, out2 = _setup_fake_moe(
        monkeypatch, num_buffers=1, max_staged_rows=6
    )
    moe2.forward_layer(
        x_bf16_2,
        logits2,
        bias2,
        layer2,
        None,
        out2,
        prefill_stager=stager2,
        stage_buf_idx=5,
        wait_stage=True,
        selective_stage=True,
    )
    names2 = [entry[0] for entry in trace2]
    route_idx = names2.index("launch_glm_route_split")
    route_entry2 = trace2[route_idx]
    assert route_entry2[2][18] is None
    assert route_entry2[2][26] is None
    assert route_entry2[2][32] is True

    sel_req_idx = names2.index("launch_selective_stage_request")
    prep_idx = names2.index("launch_selective_cold_prepare")
    wait_idx = names2.index("launch_wait_stage_complete")
    fb_idx = names2.index("launch_selective_cold_fallback_copy")
    cold_run_idx = names2.index("cold_runner")
    hbm_run_idx = names2.index("hbm_runner")
    join_idx = trace2.index(("wait_stream", "main", "cold"))
    accum_idx = names2.index("launch_accum_cold_bf16")

    assert route_idx < sel_req_idx < prep_idx < wait_idx < fb_idx < cold_run_idx
    assert trace2[sel_req_idx][1] == "cold"
    assert trace2[prep_idx][1] == "cold"
    assert trace2[wait_idx][1] == "cold"
    assert trace2[fb_idx][1] == "cold"
    assert trace2[hbm_run_idx][1] == "main"
    assert cold_run_idx < join_idx
    assert hbm_run_idx < join_idx < accum_idx
    # Selective staging runs on cold_stream after routing rather than blocking main_stream beforehand.
    assert route_idx < wait_idx


def test_selective_stager_capacity_guard_and_direct_fallback(monkeypatch):
    trace, moe, bad_stager, layer, x_bf16, router_logits, correction_bias, out = _setup_fake_moe(
        monkeypatch, cold_local_experts=8, max_staged_rows=6
    )
    with pytest.raises(ValueError, match="max_staged_rows"):
        moe.forward_layer(
            x_bf16,
            router_logits,
            correction_bias,
            layer,
            None,
            out,
            prefill_stager=bad_stager,
            selective_stage=True,
        )

    # Even when selective_stage=True, prefill_stager=None uses the direct HOST_NUMA path.
    trace.clear()
    moe.forward_layer(
        x_bf16,
        router_logits,
        correction_bias,
        layer,
        None,
        out,
        prefill_stager=None,
        selective_stage=True,
    )
    names = [entry[0] for entry in trace]
    route_entry = trace[names.index("launch_glm_route_split")]
    assert route_entry[2][18] is moe.queue_header
    assert route_entry[2][32] is False
    assert "launch_selective_stage_request" not in names

    # Reject prefill_stager whose max_csf_row_bytes is smaller than layer.csf_row_bytes.
    _, moe_csf, _, layer_csf, x_csf, logits_csf, bias_csf, out_csf = _setup_fake_moe(
        monkeypatch, cold_local_experts=6, max_staged_rows=6
    )
    small_csf_stager = csf_moe.Nvfp4CsfPrefillStager(
        num_host_experts=16,
        max_staged_rows=6,
        hidden_size=256,
        intermediate_size=128,
        max_csf_row_bytes=128,
        kernel_cache=Path("/tmp"),
        device=torch.device("cpu"),
        num_buffers=1,
    )
    with pytest.raises(ValueError, match="max_csf_row_bytes"):
        moe_csf.forward_layer(
            x_csf,
            logits_csf,
            bias_csf,
            layer_csf,
            None,
            out_csf,
            prefill_stager=small_csf_stager,
            selective_stage=True,
        )


def test_stage_seq_wraparound_and_selective_slot_alignment_invariants():
    num_slots = 4
    slot_mask = num_slots - 1

    def advance_stage_seq(cur: int) -> int:
        nxt = (cur + 1) & 0xFFFFFFFF
        return num_slots if nxt == 0 else nxt

    # Verify non-zero sequence and +1 mod 4 slot continuity across 32-bit wraparound.
    seq = 0xFFFFFFFC
    visited_slots = []
    for _ in range(8):
        assert seq != 0
        visited_slots.append((seq - 1) & slot_mask)
        seq = advance_stage_seq(seq)
    assert visited_slots == [3, 0, 1, 2, 3, 0, 1, 2]

    # Verify 1-to-1 compact slot alignment when an out-of-range entry appears in cold_src_experts.
    host_limit = 16
    cold_local_experts = 6
    src_experts = [5, -1, 19, 11]
    stage_cold_rows = [r if 0 <= r < host_limit else 0 for r in src_experts]
    assert len(stage_cold_rows) == len(src_experts)
    assert stage_cold_rows == [5, 0, 0, 11]

    compact_map = [-1] * host_limit
    dst_slots = []
    for i, e in enumerate(src_experts):
        valid = 0 <= e < host_limit
        if valid:
            compact_map[e] = i
        dst_slots.append(i if valid else -1)
    assert dst_slots == [0, -1, -1, 3]
    assert compact_map[5] == 0 and stage_cold_rows[compact_map[5]] == 5
    assert compact_map[11] == 3 and stage_cold_rows[compact_map[11]] == 11
    # Out-of-range encoded cold_id (~e) maps to sentinel cold_local_experts rather than compact slots 1 or 2.
    for bad_raw_id in (~19, -(1 << 31)):
        decoded_e = (~bad_raw_id) & 0xFFFFFFFF
        mapped = compact_map[decoded_e] if decoded_e < host_limit else -1
        resolved_id = mapped if mapped >= 0 else cold_local_experts
        assert resolved_id == cold_local_experts

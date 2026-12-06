# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime pool ownership, startup tuning graph, predictor upload, and recipe attachment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
    nvfp4_prefill_direct_pool_supported,
)
from hyperflare_recipes.components.tiered_moe.ops import (
    _op_embed_prefetch,
    _op_join_predict,
)
from hyperflare_recipes.components.tiered_moe.packer import (
    ALIGN_4K,
    DEFAULT_PREDICTOR_REPOSITORY,
    DEFAULT_PREDICTOR_REVISION,
    EMBED_RESHAPER_KEYS,
    ExpertSlabLayout,
    OffloadedLayerScales,
    SHADOW_ATTN_DIM,
    SHADOW_LAYER_KEYS,
    SHADOW_LAYER_QUANT_KEYS,
    SHADOW_SHARED_KEYS,
    TieredExpertExtentPacker,
    TieredMoeConfig,
    quantize_rowwise_int8_packed,
    resolve_predictor_weights,
    validate_offload_checkpoint,
)
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel
from ignition.preparation.execution import AsyncTransferChannel, TunedBinding, TuningGraph
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.tensor_metadata import record_numeric_tensor


def supports_direct_pool_nvfp4(
    config: TieredMoeConfig,
    layout: ExpertSlabLayout,
    device: torch.device,
) -> bool:
    """Return True when SM120+ direct-pool NVFP4 kernels cover both decode and prefill."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if layout.template_rep_spec is not None:
        return False
    impl_plan = getattr(layout, "template_impl_plan", None)
    quant_modes = getattr(impl_plan, "quant_modes", ())
    activation = str(getattr(impl_plan, "activation", "silu"))
    w13_layout = str(getattr(impl_plan, "w13_layout", "w13"))
    hidden = int(config.hidden_size)
    inter = int(config.intermediate_size)
    off_w1 = 0
    off_w2 = layout.b_w1
    off_w1s = layout.b_w1 + layout.b_w2
    off_w2s = layout.b_w1 + layout.b_w2 + layout.b_w1s
    return bool(
        "nvfp4" in quant_modes
        and layout.w1_dtype == torch.uint8
        and layout.w2_dtype == torch.uint8
        and layout.b_w1 == 2 * inter * (hidden // 2)
        and layout.b_w2 == hidden * (inter // 2)
        and layout.b_w1s == 2 * inter * (hidden // 16)
        and layout.b_w2s == hidden * (inter // 16)
        and layout.slab_bytes % 256 == 0
        and all(off % 16 == 0 for off in (off_w1, off_w2, off_w1s, off_w2s))
        and nvfp4_prefill_direct_pool_supported(
            k=hidden,
            inter=inter,
            m=16,
            top_k=config.top_k,
            activation=activation,
            w13_layout=w13_layout,
            source_tile_m=64,
        )
    )


def _create_dedicated_stream(device: torch.device) -> tuple[int, Any]:
    """Create a high-priority non-blocking CUDA stream outside PyTorch's round-robin pool."""
    from cuda.bindings import driver as cuda

    with torch.cuda.device(device):
        pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
        if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
            status, handle = cuda.cuStreamCreateWithPriority(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest,
            )
        else:
            status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cannot create tiered MoE prefetch stream: {status}")
    return int(handle), handle


class TieredMoeRuntime:
    """Owns Helios AsyncTransfer pools, 3-tier GPU directory, predictors, and optional staging."""

    def __init__(
        self,
        config: TieredMoeConfig,
        packer: TieredExpertExtentPacker,
        *,
        router_weights: tuple[torch.Tensor, ...],
        router_biases: tuple[torch.Tensor | None, ...] | None = None,
        device: torch.device,
        kernel_cache: Path,
        core_storage: Any,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.cache_dir = str(Path(kernel_cache).resolve())
        self.dir_path, self.seg_paths, self.layout = packer.finalize()
        self.layer_scales = tuple(packer.layer_scales)
        for scales in self.layer_scales:
            scales.bind_runtime(self)
        self.router_weights = tuple(w.contiguous() for w in router_weights)
        use_int8_router = (
            config.predictor_mode in ("learned", "direct")
            and config.hidden_size >= 64
            and (config.hidden_size % 32) == 0
            and all(w.ndim == 2 and w.dtype == torch.bfloat16 for w in self.router_weights)
        )
        if use_int8_router:
            self.pred_router_weights = tuple(
                persistent_copy(quantize_rowwise_int8_packed(w)) for w in self.router_weights
            )
            for t in self.pred_router_weights:
                record_numeric_tensor(t)
        else:
            self.pred_router_weights = self.router_weights
        self.router_biases = (
            tuple(b.contiguous() if b is not None else None for b in router_biases)
            if router_biases is not None
            else (None,) * config.num_layers
        )
        self.mod = init_tiered_kernel(Path(self.cache_dir))

        L, E = config.num_layers, config.num_experts
        total_experts = L * E
        slab_bytes = self.layout.slab_bytes
        self.slab_bytes = int(slab_bytes)
        self.control_bytes = 256 + config.ring_capacity * 64 + config.completion_slots * 8
        self.direct_pool_nvfp4 = supports_direct_pool_nvfp4(config, self.layout, self.device)
        self.prefill_wave_cap = max(1, min(E, config.s_active_max) // 2)

        # 1. Runtime-sized DEVICE_POOL (back only prep_slots during capture so oversized models export on 1 GPU).
        prep_slots = min(total_experts, max(config.s_active_max, 64))
        if core_storage is not None:
            self.device_pool = core_storage.device_allocate(
                "tiered_moe_device_pool",
                shape=(prep_slots, slab_bytes),
                dtype=torch.uint8,
                group="DEVICE_POOL",
                maximum=total_experts,
                units=prep_slots,
                minimum=prep_slots,
            )
            self.control_region = core_storage.host_allocate(
                "tiered_moe_control",
                shape=(self.control_bytes,),
                dtype=torch.uint8,
            )
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = False  # Owned by core_storage.host_regions.
        else:
            from b12x.sequence import MappedHostAllocation

            self.device_pool = persistent_zeros((prep_slots, slab_bytes), dtype=torch.uint8, device=self.device)
            self.control_region = MappedHostAllocation((self.control_bytes,), torch.uint8, self.device)
            self.control_region.host_view.zero_()
            self.control_tensor = self.control_region.device_view
            self._owns_control_region = True

        # 2. Persistent completion slots, directory metadata, and startup status buffer.
        self.device_completions = persistent_zeros((config.completion_slots,), dtype=torch.int64, device=self.device)
        self.dir_meta = persistent_zeros((16 + 4 * L,), dtype=torch.int64, device=self.device)
        self.init_status = persistent_zeros((1,), dtype=torch.int32, device=self.device)

        # 3. Persistent 3-tier directory state (~10 MiB total across L * E experts and max_slots).
        self.max_vram_slots = total_experts
        self.max_ram_slots = total_experts
        self.vram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_is_bypass = persistent_zeros((total_experts,), dtype=torch.int32, device=self.device)
        self.inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.ram_inflight_slot = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_comp = persistent_copy(torch.full((total_experts,), -1, dtype=torch.int32, device=self.device))
        self.ram_inflight_cookie = persistent_zeros((total_experts,), dtype=torch.int64, device=self.device)
        self.admit_score = persistent_zeros((total_experts,), dtype=torch.int32, device=self.device)

        self.vram_owner = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_last_use = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_pin_step = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)
        self.vram_slot_comp = persistent_copy(torch.full((self.max_vram_slots,), -1, dtype=torch.int32, device=self.device))
        self.vram_slot_cookie = persistent_zeros((self.max_vram_slots,), dtype=torch.int64, device=self.device)

        self.ram_owner = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_last_use = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)
        self.ram_slot_comp = persistent_copy(torch.full((self.max_ram_slots,), -1, dtype=torch.int32, device=self.device))
        self.ram_slot_cookie = persistent_zeros((self.max_ram_slots,), dtype=torch.int64, device=self.device)

        self.state_tensors: list[torch.Tensor] = [
            self.control_tensor, self.device_completions, self.dir_meta,
            self.vram_slot, self.ram_slot,
            self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
            self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
            self.admit_score,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
        ]
        self._state_reads: list[torch.Tensor] = [
            t for i, t in enumerate(self.state_tensors) if i != 2
        ]
        for t in self.state_tensors[1:]:
            record_numeric_tensor(t)

        # Validate and load optional knapsack priorities and ShadowRecurDepthAttn / Embed-Reshaper weights
        # before allocating GPU buffers so missing or malformed checkpoints fail fast.
        self.k_dma = config.k_dma
        self.k_nvme = config.k_nvme
        raw_ckpt: dict[str, torch.Tensor] | None = None
        schema_info = {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}
        if config.predictor_weights_path is not None:
            weights_path = Path(config.predictor_weights_path)
            if not weights_path.exists():
                raise FileNotFoundError(f"offload predictor weights not found: {weights_path}")
            raw_ckpt = load_file(str(weights_path))
            schema_info = validate_offload_checkpoint(
                raw_ckpt,
                num_layers=L,
                num_experts=E,
                hidden_size=config.hidden_size,
                require_shadow_recur=(config.predictor_mode == "learned"),
            )

        # 4. Small per-step scratch buffers for active list, wait cookies, prefill waves, and predictors.
        S_max = config.s_active_max
        self.active_count = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.active_expert_ids = persistent_zeros((S_max,), dtype=torch.int32, device=self.device)
        self.gather_src_slots = persistent_zeros((S_max,), dtype=torch.int32, device=self.device)
        self.wait_comp_slots = persistent_copy(torch.full((S_max,), -1, dtype=torch.int32, device=self.device))
        self.wait_cookies = persistent_zeros((S_max,), dtype=torch.int64, device=self.device)
        self.active_tensors: list[torch.Tensor] = [
            self.active_count, self.active_expert_ids, self.gather_src_slots,
            self.wait_comp_slots, self.wait_cookies,
        ]
        self._active_reads: list[torch.Tensor] = self.active_tensors[1:]

        wave_buf_len = 2 * self.prefill_wave_cap
        self.prefill_expert_tile_base = persistent_zeros((E + 1,), dtype=torch.int32, device=self.device)
        self.prefill_slot_map = persistent_copy(torch.full((E,), -1, dtype=torch.int32, device=self.device))
        self.prefill_active_flag = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.prefill_cold_experts = persistent_zeros((E,), dtype=torch.int32, device=self.device)
        self.prefill_cold_count = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.prefill_wave_slots = persistent_copy(torch.full((wave_buf_len,), -1, dtype=torch.int32, device=self.device))
        self.prefill_wave_comp = persistent_copy(torch.full((wave_buf_len,), -1, dtype=torch.int32, device=self.device))
        self.prefill_wave_cookies = persistent_zeros((wave_buf_len,), dtype=torch.int64, device=self.device)
        self.prefill_wave_rslots = persistent_copy(torch.full((wave_buf_len,), -1, dtype=torch.int32, device=self.device))
        self.prefill_wave_tensors: tuple[torch.Tensor, ...] = (
            self.prefill_expert_tile_base,
            self.prefill_slot_map,
            self.prefill_active_flag,
            self.prefill_cold_experts,
            self.prefill_cold_count,
            self.prefill_wave_slots,
            self.prefill_wave_comp,
            self.prefill_wave_cookies,
            self.prefill_wave_rslots,
        )

        if config.predictor_mode == "learned":
            d_model = schema_info["d_model"]
            d_feat = max(d_model, schema_info["max_embed_r"], 8)
            self.feat_scratch = persistent_zeros((2, 8, d_feat), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros(
                (2 * 8 * E + 4 * 8 * d_model + 2 * 8 * 512,), dtype=torch.float32, device=self.device,
            )
            self.shadow_state = persistent_zeros((8, d_model), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((L, 2, 8, SHADOW_ATTN_DIM), dtype=torch.float32, device=self.device)
        elif config.predictor_mode == "direct":
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros((2 * 8 * E,), dtype=torch.float32, device=self.device)
            self.shadow_state = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        else:
            self.feat_scratch = persistent_zeros((1,), dtype=torch.bfloat16, device=self.device)
            self.logits_scratch = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_state = persistent_zeros((1,), dtype=torch.float32, device=self.device)
            self.shadow_kv_cache = persistent_zeros((1,), dtype=torch.float32, device=self.device)
        self.pred_num_valid = persistent_zeros((1,), dtype=torch.int32, device=self.device)
        self.pred_scratch: list[torch.Tensor] = [
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid,
        ]
        self._pred_reads: list[torch.Tensor] = self.pred_scratch[1:]
        for t in (*self.active_tensors, *self.prefill_wave_tensors, *self.pred_scratch):
            record_numeric_tensor(t)

        # 5. Optional contiguous S_max staging buffer. Skipped on SM120 NVFP4 where direct-pool
        #    decode and prefill read DEVICE_POOL directly, returning 100% of staging VRAM to DEVICE_POOL.
        self.stg_w1: torch.Tensor | None = None
        self.stg_w2: torch.Tensor | None = None
        self.stg_w1s: torch.Tensor | None = None
        self.stg_w2s: torch.Tensor | None = None
        self.stg_a1g: torch.Tensor | None = None
        self.stg_w1a: torch.Tensor | None = None
        self.stg_a2g: torch.Tensor | None = None
        self.stg_w2a: torch.Tensor | None = None
        self.stg_rep_workspace: torch.Tensor | None = None
        self.staging_tensors: list[torch.Tensor] = []
        self.staged_experts_weights: fused_moe.PreparedExperts | None = None
        if not self.direct_pool_nvfp4:
            self.ensure_staging()

        # 6. Upload validated knapsack weights, priority order, and ShadowRecurDepthAttn / Embed-Reshaper tensors.
        self.shadow_shared_weights: list[torch.Tensor] = []
        self.layer_pred_weights: dict[int, list[torch.Tensor | None]] = {}
        self.layer_pred_meta: dict[int, tuple[float, float, float, float, float, float, int]] = {}
        self.layer_inv_h_scale: dict[int, float] = {}
        self.embed_pred_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.embed_pred_meta: dict[int, tuple[float, float, float, int, int]] = {}
        layer_w_cpu = torch.full((L,), 1.0 / L, dtype=torch.float32)
        prio_cpu = torch.arange(E, dtype=torch.int32).unsqueeze(0).expand(L, E).contiguous()

        if raw_ckpt is not None:
            if "knapsack.layer_weights" in raw_ckpt:
                layer_w_cpu = raw_ckpt["knapsack.layer_weights"].float().contiguous()
            if "knapsack.priority_order" in raw_ckpt:
                prio_cpu = raw_ckpt["knapsack.priority_order"].to(torch.int32).contiguous()
            if "predictor.k_dma" in raw_ckpt:
                self.k_dma = max(1, int(raw_ckpt["predictor.k_dma"].reshape(-1)[0].item()))
            if "predictor.k_nvme" in raw_ckpt:
                self.k_nvme = max(1, int(raw_ckpt["predictor.k_nvme"].reshape(-1)[0].item()))

            if config.predictor_mode == "learned":
                d_model = schema_info["d_model"]
                e_dim = schema_info["e_dim"]
                r_ins_ok = all(
                    int(raw_ckpt[f"L{l}.lora_a"].shape[0]) >= 64
                    and (int(raw_ckpt[f"L{l}.lora_a"].shape[0]) % 16) == 0
                    for l in range(L - 1)
                )
                use_int8_pred = (
                    config.hidden_size >= 64
                    and (config.hidden_size % 16) == 0
                    and d_model >= 64
                    and (d_model % 16) == 0
                    and e_dim >= 64
                    and (e_dim % 16) == 0
                    and r_ins_ok
                )
                for sk in SHADOW_SHARED_KEYS:
                    raw_t = raw_ckpt[sk].to(device=self.device, dtype=torch.bfloat16).contiguous()
                    if use_int8_pred and raw_t.ndim == 2:
                        t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                    else:
                        t = persistent_copy(raw_t)
                    record_numeric_tensor(t)
                    self.shadow_shared_weights.append(t)
                for l in range(L - 1):
                    items: list[torch.Tensor | None] = []
                    for k in SHADOW_LAYER_KEYS:
                        full_k = f"L{l}.{k}"
                        if full_k in raw_ckpt:
                            raw_t = raw_ckpt[full_k].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            if use_int8_pred and k in SHADOW_LAYER_QUANT_KEYS and raw_t.ndim == 2:
                                t = persistent_copy(quantize_rowwise_int8_packed(raw_t))
                            else:
                                t = persistent_copy(raw_t)
                            record_numeric_tensor(t)
                            items.append(t)
                        else:
                            items.append(None)
                    self.layer_pred_weights[l] = items
                    meta_k = f"L{l}.meta"
                    if meta_k in raw_ckpt:
                        m = raw_ckpt[meta_k].float().tolist()
                        use_cal = 1 if m[2] > 0.0 else 0
                        self.layer_pred_meta[l] = (
                            float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), use_cal,
                        )
                        if len(m) >= 7:
                            self.layer_inv_h_scale[l] = float(m[6])
                    else:
                        self.layer_pred_meta[l] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
                for el in (0, 1, 2, 3):
                    if el < L and f"embed_L{el}.fc1_w" in raw_ckpt:
                        ed_list = []
                        for k in EMBED_RESHAPER_KEYS:
                            t = persistent_copy(
                                raw_ckpt[f"embed_L{el}.{k}"].to(device=self.device, dtype=torch.bfloat16).contiguous()
                            )
                            record_numeric_tensor(t)
                            ed_list.append(t)
                        self.embed_pred_weights[el] = tuple(ed_list)
                        em_k = f"embed_L{el}.meta"
                        if em_k in raw_ckpt:
                            em = raw_ckpt[em_k].float().tolist()
                            top_k_m = int(round(em[3])) if len(em) >= 4 else 0
                            self.embed_pred_meta[el] = (
                                float(em[0]), float(em[1]), float(em[2]), 1 if em[1] > 0.0 else 0, top_k_m,
                            )
                        else:
                            self.embed_pred_meta[el] = (1.0, 0.0, 0.0, 0, 0)

        self.layer_weights = persistent_copy(layer_w_cpu.to(device=self.device))
        self.priority_order = persistent_copy(prio_cpu.to(device=self.device))
        record_numeric_tensor(self.layer_weights)
        record_numeric_tensor(self.priority_order)

        # Dedicated high-priority CUDA stream outside PyTorch's pool for concurrent predictor overlap.
        # Named `stream_handle` so Ignition's AOT ForwardCache rebinds it across runs.
        if config.predictor_mode != "none":
            self.stream_handle, self._prefetch_stream_raw = _create_dedicated_stream(self.device)
        else:
            self.stream_handle, self._prefetch_stream_raw = 0, None
        self._init_graph: Any = None
        self._closed = False

    def ensure_staging(self) -> fused_moe.PreparedExperts:
        """Lazily allocate the shared contiguous S_max staging buffer for staged fallback paths."""
        if self.staged_experts_weights is not None:
            return self.staged_experts_weights

        S_max = self.config.s_active_max
        e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)

        def _alloc_staging(shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
            # Inductor's pattern matcher skips auto_functionalized_v2 nodes whose mutated base
            # tensor uses float8_e8m0fnu. Back those buffers with uint8 for wait_and_gather while
            # exposing the typed view to b12x.
            if e8m0_dtype is not None and dtype == e8m0_dtype:
                raw = persistent_empty(shape, dtype=torch.uint8, device=self.device)
                return raw.view(dtype), raw
            tensor = persistent_empty(shape, dtype=dtype, device=self.device)
            return tensor, tensor

        self.stg_w1, stg_w1_mut = _alloc_staging((S_max, *self.layout.w1_shape), self.layout.w1_dtype)
        self.stg_w2, stg_w2_mut = _alloc_staging((S_max, *self.layout.w2_shape), self.layout.w2_dtype)
        self.stg_w1s, stg_w1s_mut = _alloc_staging((S_max, *self.layout.w1s_shape), self.layout.w1s_dtype)
        self.stg_w2s, stg_w2s_mut = _alloc_staging((S_max, *self.layout.w2s_shape), self.layout.w2s_dtype)
        self.stg_a1g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w1a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_a2g = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.stg_w2a = persistent_copy(torch.ones((S_max,), dtype=torch.float32, device=self.device))
        self.staging_tensors = [
            stg_w1_mut, stg_w2_mut, stg_w1s_mut, stg_w2s_mut,
            self.stg_a1g, self.stg_w1a, self.stg_a2g, self.stg_w2a,
        ]
        for t in self.staging_tensors:
            record_numeric_tensor(t)

        stg_impl_plan = replace(self.layout.template_impl_plan, num_experts=S_max)
        stg_outer_plan = replace(
            self.layout.template_outer_plan,
            geometry=replace(self.layout.template_outer_plan.geometry, num_experts=S_max),
            _impl=stg_impl_plan,
        )
        stg_rep = None
        self.stg_rep_workspace = None
        if self.layout.template_rep_spec is not None:
            spec = self.layout.template_rep_spec
            rep_kwargs: dict[str, Any] = {
                spec.field_names[0]: self.stg_w1,
                spec.field_names[1]: self.stg_w2,
                spec.field_names[2]: self.stg_w1s,
                spec.field_names[3]: self.stg_w2s,
                "num_experts": S_max,
                **spec.scalar_meta,
            }
            if spec.has_global_scales:
                rep_kwargs["w13_global_scale"] = self.stg_w1a
                rep_kwargs["w2_global_scale"] = self.stg_w2a
            if spec.workspace_spec is not None:
                ws_shape, ws_dtype = spec.workspace_spec
                self.stg_rep_workspace = persistent_zeros(ws_shape, dtype=ws_dtype, device=self.device)
                record_numeric_tensor(self.stg_rep_workspace)
                rep_kwargs["workspace"] = self.stg_rep_workspace
            stg_rep = spec.rep_cls(
                quant_mode=spec.quant_mode,
                layout=spec.layout,
                value=spec.val_cls(**rep_kwargs),
            )
        stg_impl = self.layout.template_impl_type(
            plan=stg_impl_plan,
            a1_gscale=self.stg_a1g, w1_fp4=self.stg_w1, w1_blockscale=self.stg_w1s, w1_alphas=self.stg_w1a,
            a2_gscale=self.stg_a2g, w2_fp4=self.stg_w2, w2_blockscale=self.stg_w2s, w2_alphas=self.stg_w2a,
            representation=stg_rep,
        )
        self.staged_experts_weights = fused_moe.PreparedExperts(plan=stg_outer_plan, _impl=stg_impl)
        return self.staged_experts_weights

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        """Register Helios AsyncTransfer and TuningGraph buffers in the execution buffer map."""
        buffers["tiered_moe_device_pool"] = self.device_pool
        buffers["tiered_moe_control"] = self.control_tensor
        buffers["tiered_moe_device_completions"] = self.device_completions
        buffers["tiered_moe_dir_meta"] = self.dir_meta
        buffers["tiered_moe_init_status"] = self.init_status

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Exclude runtime-initialized staging and scratch buffers from the exported core snapshot."""
        tensors: list[torch.Tensor] = []
        if self.stg_w1 is not None:
            assert self.stg_w2 is not None and self.stg_w1s is not None and self.stg_w2s is not None
            tensors.extend((self.stg_w1, self.stg_w2, self.stg_w1s, self.stg_w2s))
            if self.stg_rep_workspace is not None:
                tensors.append(self.stg_rep_workspace)
        tensors.extend((
            *self.prefill_wave_tensors,
            self.feat_scratch, self.logits_scratch, self.shadow_state, self.shadow_kv_cache,
            self.pred_num_valid,
            self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
            self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
        ))
        return tuple((t.data_ptr(), t.numel() * t.element_size()) for t in tensors)

    def async_transfer_channel(self) -> AsyncTransferChannel:
        """Build the Helios Execution.async_transfers manifest entry."""
        max_ram = self.config.max_host_pool_bytes
        if max_ram == 0:
            max_ram = self.config.num_layers * self.config.num_experts * self.layout.slab_bytes
        return AsyncTransferChannel(
            name=self.config.channel_name,
            device_pool="tiered_moe_device_pool",
            control_buffer="tiered_moe_control",
            control_offset=0,
            control_bytes=self.control_bytes,
            device_completions_buffer="tiered_moe_device_completions",
            device_completions_offset=0,
            completion_slots=self.config.completion_slots,
            ring_capacity=self.config.ring_capacity,
            max_host_pool_bytes=max_ram,
            alignment=ALIGN_4K,
            extent_directory=str(self.dir_path),
            extent_segments=tuple(str(p) for p in self.seg_paths),
        )

    def build_startup_tuning_graph(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: tuple[str, ...],
    ) -> tuple[dict[str, TuningGraph], dict[str, tuple[TunedBinding, ...]]]:
        """Capture tiered_moe_init into a startup TuningGraph executed after Helios maps pools."""
        L, E = self.config.num_layers, self.config.num_experts
        min_bypass = max(self.config.s_active_max, self.config.top_k * 8)

        def _launch():
            self.mod.tiered_moe_init(
                self.control_tensor, self.device_completions, self.dir_meta,
                self.layer_weights, self.priority_order,
                self.vram_slot, self.ram_slot,
                self.inflight_slot, self.inflight_is_bypass, self.inflight_comp, self.inflight_cookie,
                self.ram_inflight_slot, self.ram_inflight_comp, self.ram_inflight_cookie,
                self.admit_score,
                self.vram_owner, self.vram_last_use, self.vram_pin_step, self.vram_slot_comp, self.vram_slot_cookie,
                self.ram_owner, self.ram_last_use, self.ram_slot_comp, self.ram_slot_cookie,
                self.init_status,
                L, E, self.layout.slab_bytes, self.max_vram_slots, self.max_ram_slots,
                min_bypass, self.config.s_active_max,
            )

        with torch.cuda.stream(stream):
            _launch()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
            _launch()
        stream.synchronize()
        if core_storage is not None:
            record_export_graph(graph, core_storage)
        self._init_graph = graph
        tuner = TuningGraph(
            graph=graph,
            outputs=("tiered_moe_dir_meta",),
            status_buffer="tiered_moe_init_status",
        )
        binding = TunedBinding(buffer="tiered_moe_dir_meta", tuning_graph="tiered_moe_init")
        bindings = {name: (binding,) for name in serving_graph_names}
        return {"tiered_moe_init": tuner}, bindings

    @classmethod
    def from_weights(cls, weights: Any) -> TieredMoeRuntime | None:
        """Recover the bound runtime from any ``OffloadedLayerScales`` held inside ``weights``."""
        for layer in getattr(weights, "layers", ()):
            if isinstance(layer, OffloadedLayerScales) and layer.runtime is not None:
                return layer.runtime
            children = (
                layer.values() if isinstance(layer, Mapping)
                else (vars(layer).values() if hasattr(layer, "__dict__") else ())
            )
            for child in children:
                if isinstance(child, OffloadedLayerScales) and child.runtime is not None:
                    return child.runtime
                experts = getattr(child, "experts", None)
                if isinstance(experts, OffloadedLayerScales) and experts.runtime is not None:
                    return experts.runtime
        return None

    def embed_prefetch(
        self,
        embedding: torch.Tensor,
        num_valid_tokens: torch.Tensor | None,
        *,
        spec_width: int | None = None,
    ) -> None:
        """Pre-warm Layers 0..3 from token embeddings right after the embedding lookup."""
        if self.config.predictor_mode != "learned" or not self.embed_pred_weights:
            return
        if embedding.shape[0] > max(8, self.config.max_decode_tokens):
            return  # Decode / low-concurrency speculative path only.
        if (
            embedding.shape[0] == 1
            and self.direct_pool_nvfp4
            and self.slab_bytes < (8 << 20)
        ):
            return  # Single-token small-slab direct-pool decode skips per-token lookahead overhead.
        width = min(int(embedding.shape[0]), 8) if spec_width is None else spec_width
        dma_hi = 36 if self.config.num_experts >= 512 else 14
        nvme_hi = 32 if self.config.num_experts >= 512 else 16
        m_dma = max(8, min(dma_hi, int(round(self.config.top_k * (0.85 + 0.30 * max(width - 1, 0))))))
        m_nvme = max(10, min(nvme_hi, int(round(self.config.top_k * (1.00 + 0.30 * max(width - 1, 0))))))
        for el in sorted(self.embed_pred_weights):
            m_dma_el = m_dma if el < self.k_dma else 0
            m_nvme_el = m_nvme if el < self.k_nvme else 0
            if m_dma_el == 0 and m_nvme_el == 0:
                continue
            fc1_w, fc1_b, fc2_w, fc2_b = self.embed_pred_weights[el]
            gamma_e, cal_a, cal_b, use_cal, top_k_m = self.embed_pred_meta.get(el, (1.0, 0.0, 0.0, 0, 0))
            _op_embed_prefetch(
                self.dir_meta, self._state_reads, self.feat_scratch, self._pred_reads,
                embedding, num_valid_tokens,
                fc1_w, fc1_b, fc2_w, fc2_b,
                self.pred_router_weights[el], self.router_biases[el],
                el, m_dma_el, m_nvme_el, width, self.config.router_score_code,
                self.config.max_bg_inflight, gamma_e, cal_a, cal_b, use_cal, top_k_m, self.cache_dir,
            )

    def horizons_for_layer(self, layer: int) -> tuple[int, int]:
        L = self.config.num_layers
        tl_dma = (layer + self.k_dma) if (layer + self.k_dma < L) else ((layer + 1) if (layer + 1 < L) else -1)
        tl_nvme = (layer + self.k_nvme) if (layer + self.k_nvme < L) else -1
        return tl_dma, tl_nvme

    def join_pending_predict(self, pending: tuple[Any, ...], dep: torch.Tensor) -> None:
        """Join an asynchronous predictor branch started by an earlier layer before dependent work."""
        pred_source, ids, weights, num_valid_tokens = pending
        _op_join_predict(
            self.dir_meta, self.feat_scratch,
            pred_source, ids, weights, num_valid_tokens,
            dep, self.stream_handle,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Omit non-picklable CUDA/Cython handles when Ignition serializes forwards for AOT workers."""
        state = self.__dict__.copy()
        for key in (
            "mod",
            "_prefetch_stream_raw",
            "control_region",
            "_init_graph",
            "staged_experts_weights",
            "layout",
        ):
            state[key] = None
        return state

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._init_graph is not None:
            self._init_graph.reset()
            self._init_graph = None
        if self._prefetch_stream_raw is not None:
            from cuda.bindings import driver as cuda

            with torch.cuda.device(self.device):
                cuda.cuStreamDestroy(self._prefetch_stream_raw)
            self._prefetch_stream_raw = None
        if self._owns_control_region and self.control_region is not None:
            self.control_region.close()
            self.control_region = None


TIERED_MOE_NAMESPACE_KEYS = ("tiered_moe_offload", "tiered_moe_weights")


class TieredMoeAttachment:
    """Recipe-agnostic preparation lifecycle wrapper for tiered MoE offloading.

    Always returns an instance from :meth:`configure` (an inactive no-op when
    ``params.enabled`` is ``False``), keeping recipe ``bootstrap.py`` free of
    repeated configuration, buffer-registration, tuning-graph, and teardown glue.
    """

    def __init__(
        self,
        params: Any,
        config: TieredMoeConfig | None = None,
        packer: TieredExpertExtentPacker | None = None,
        *,
        slab_packer: TieredExpertExtentPacker | None = None,
        kernel_cache: Path | None = None,
    ) -> None:
        self.params = params
        self.config = config
        self.packer = packer
        self.slab_packer = slab_packer
        self.kernel_cache = kernel_cache
        self.runtime: TieredMoeRuntime | None = None

    @property
    def enabled(self) -> bool:
        return self.packer is not None

    @property
    def shares_resident_slabs(self) -> bool:
        return self.slab_packer is not None

    @classmethod
    def resolve_parameters(
        cls,
        params: Any,
        *,
        model_tag: str,
        hub_cache: Path | str | None = None,
    ) -> Any:
        """Resolve predictor mode and download pinned Hugging Face weights once before rank launch."""
        if params is None or not params.enabled:
            return params
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        default_tag = getattr(params, "default_predictor_model", None) or model_tag
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=default_tag,
            hub_cache=hub_cache,
        )
        return replace(
            params,
            predictor_mode=mode,
            predictor_weights=None if weights_path is None else str(weights_path),
        )

    @classmethod
    def configure(
        cls,
        params: Any,
        *,
        model_tag: str,
        num_layers: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        kernel_cache: Path,
        hub_cache: Path | str | None = None,
        s_active_decode: int = 64,
        s_active_prefill: int = 64,
        max_decode_tokens: int = 8,
        is_sigmoid_router: bool = False,
        router_score_mode: str | None = None,
        k_dma: int = 2,
        k_nvme: int = 4,
        rank: int = 0,
        world_size: int = 1,
    ) -> TieredMoeAttachment:
        if params is None or not params.enabled:
            if params is not None and getattr(params, "extents_dir", None) is not None:
                base_extents_dir = Path(params.extents_dir)
                extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}" if world_size > 1 else base_extents_dir
                cfg = TieredMoeConfig(
                    num_layers=num_layers,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    top_k=top_k,
                    extents_dir=extents_dir,
                    predictor_mode="none",
                    predictor_weights_path=None,
                    s_active_decode=s_active_decode,
                    s_active_prefill=s_active_prefill,
                    max_decode_tokens=max_decode_tokens,
                    is_sigmoid_router=is_sigmoid_router,
                    router_score_mode=router_score_mode,
                    k_dma=k_dma,
                    k_nvme=k_nvme,
                    rank=rank,
                    world_size=world_size,
                )
                return cls(params, cfg, packer=None, slab_packer=TieredExpertExtentPacker(cfg), kernel_cache=kernel_cache)
            return cls(params)
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        default_tag = getattr(params, "default_predictor_model", None) or model_tag
        weights_path = resolve_predictor_weights(
            mode,
            params.predictor_weights,
            model_tag=default_tag,
            hub_cache=hub_cache,
        )
        base_extents_dir = (
            Path(params.extents_dir)
            if params.extents_dir is not None
            else Path(kernel_cache) / "tiered-moe-extents" / model_tag
        )
        extents_dir = base_extents_dir / f"tp{world_size}_rank{rank}" if world_size > 1 else base_extents_dir
        cfg = TieredMoeConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            extents_dir=extents_dir,
            predictor_mode=mode,
            predictor_weights_path=weights_path,
            s_active_decode=s_active_decode,
            s_active_prefill=s_active_prefill,
            max_decode_tokens=max_decode_tokens,
            is_sigmoid_router=is_sigmoid_router,
            router_score_mode=router_score_mode,
            k_dma=k_dma,
            k_nvme=k_nvme,
            rank=rank,
            world_size=world_size,
        )
        return cls(params, cfg, TieredExpertExtentPacker(cfg), kernel_cache=kernel_cache)

    @staticmethod
    def identity_fields_for(params: Any) -> dict[str, str]:
        """Return deterministic forward-cache identity fields when offloading is enabled."""
        if params is None or not params.enabled:
            return {}
        mode = params.resolved_predictor_mode() if hasattr(params, "resolved_predictor_mode") else params.predictor_mode
        weights_id = str(params.predictor_weights) if params.predictor_weights is not None else ""
        if not weights_id and mode == "learned":
            default_tag = getattr(params, "default_predictor_model", None)
            if default_tag:
                weights_id = (
                    f"{DEFAULT_PREDICTOR_REPOSITORY}@{DEFAULT_PREDICTOR_REVISION}:"
                    f"{default_tag}/model.safetensors"
                )
        return {
            "tiered_moe_offload": mode,
            "tiered_moe_weights": weights_id,
        }

    def identity_fields(self) -> dict[str, str]:
        return self.identity_fields_for(self.params)

    def bind_weights(
        self,
        weights: Any,
        *,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Discover offloaded MoE layers in ``weights``, extract their routers, and bind the runtime.

        No-op when offloading is disabled (never inspects ``weights``).
        """
        if not self.enabled:
            if self.slab_packer is not None:
                from b12x.moe import fused_moe

                resident: list[fused_moe.PreparedExperts] = []
                for layer in getattr(weights, "layers", ()):
                    children = vars(layer).values() if hasattr(layer, "__dict__") else ()
                    for child in children:
                        experts = getattr(child, "experts", None)
                        if isinstance(experts, fused_moe.PreparedExperts):
                            resident.append(experts)
                assert self.config is not None
                if len(resident) != self.config.num_layers:
                    raise ValueError(
                        f"expected {self.config.num_layers} resident MoE layers in weights, found {len(resident)}"
                    )
                for layer_idx, experts in enumerate(resident):
                    self.slab_packer.attach_resident_layer(layer_idx, experts)
                self.slab_packer.finalize()
            return None
        discovered: list[tuple[int, torch.Tensor, torch.Tensor | None]] = []
        for layer in getattr(weights, "layers", ()):
            children = vars(layer).values() if hasattr(layer, "__dict__") else ()
            for child in children:
                experts = getattr(child, "experts", None)
                if isinstance(experts, OffloadedLayerScales):
                    router = getattr(child, "router", None)
                    if router is None:
                        raise ValueError(
                            f"offloaded MoE layer {experts.layer} container lacks a 'router' tensor"
                        )
                    bias = getattr(child, "correction", None)
                    discovered.append((experts.layer, router, bias))
        discovered.sort(key=lambda item: item[0])
        assert self.config is not None
        if len(discovered) != self.config.num_layers:
            raise ValueError(
                f"expected {self.config.num_layers} offloaded MoE layers in weights, found {len(discovered)}"
            )
        router_weights = tuple(router for _, router, _ in discovered)
        has_biases = any(bias is not None for _, _, bias in discovered)
        router_biases = tuple(bias for _, _, bias in discovered) if has_biases else None
        return self.bind_routers(
            router_weights,
            router_biases=router_biases,
            device=device,
            core_storage=core_storage,
        )

    def bind_routers(
        self,
        router_weights: Sequence[torch.Tensor],
        *,
        router_biases: Sequence[torch.Tensor | None] | None = None,
        device: torch.device,
        core_storage: Any,
    ) -> TieredMoeRuntime | None:
        """Finalize packed extents, allocate runtime pools, and bind scales to the runtime."""
        if not self.enabled:
            if self.slab_packer is not None:
                from b12x.moe import fused_moe

                resident: list[fused_moe.PreparedExperts] = []
                for layer in getattr(weights, "layers", ()):
                    children = vars(layer).values() if hasattr(layer, "__dict__") else ()
                    for child in children:
                        experts = getattr(child, "experts", None)
                        if isinstance(experts, fused_moe.PreparedExperts):
                            resident.append(experts)
                assert self.config is not None
                if len(resident) != self.config.num_layers:
                    raise ValueError(
                        f"expected {self.config.num_layers} resident MoE layers in weights, found {len(resident)}"
                    )
                for layer_idx, experts in enumerate(resident):
                    self.slab_packer.attach_resident_layer(layer_idx, experts)
                self.slab_packer.finalize()
            return None
        assert self.config is not None and self.packer is not None and self.kernel_cache is not None
        self.runtime = TieredMoeRuntime(
            self.config,
            self.packer,
            router_weights=tuple(router_weights),
            router_biases=None if router_biases is None else tuple(router_biases),
            device=device,
            kernel_cache=self.kernel_cache,
            core_storage=core_storage,
        )
        return self.runtime

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        if self.runtime is not None:
            self.runtime.register_buffers(buffers)

    def export_kwargs(
        self,
        *,
        stream: torch.cuda.Stream,
        graph_pool: Any,
        core_storage: Any,
        serving_graph_names: Sequence[str],
        tuning_graphs: Mapping[str, TuningGraph] | None = None,
        tuned_bindings: Mapping[str, tuple[TunedBinding, ...]] | None = None,
        async_transfers: tuple[AsyncTransferChannel, ...] = (),
    ) -> dict[str, Any]:
        """Build and merge startup tuning graphs, bindings, and async-transfer channels."""
        merged_graphs = {} if tuning_graphs is None else dict(tuning_graphs)
        merged_bindings = {} if tuned_bindings is None else dict(tuned_bindings)
        merged_channels = tuple(async_transfers)
        if self.runtime is not None:
            new_graphs, new_bindings = self.runtime.build_startup_tuning_graph(
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(serving_graph_names),
            )
            merged_graphs.update(new_graphs)
            for name, bindings in new_bindings.items():
                merged_bindings[name] = (*merged_bindings.get(name, ()), *bindings)
            merged_channels = (*merged_channels, self.runtime.async_transfer_channel())
        result: dict[str, Any] = {
            "tuning_graphs": merged_graphs,
            "tuned_bindings": merged_bindings,
            "async_transfers": merged_channels,
        }
        if self.slab_packer is not None:
            result["strided_initializers"] = self.slab_packer.build_strided_initializers()
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return () if self.runtime is None else self.runtime.zero_ranges()

    def resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close_resources(self) -> tuple[Any, ...]:
        return () if self.runtime is None else (self.runtime,)

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded shard-by-shard checkpoint loader for Ergo MXFP4 experts and DSpark draft weights."""

from dataclasses import dataclass
import gc
import json
from pathlib import Path

import torch
from safetensors import safe_open

from hyperflare_recipes.components.ergo_residual_norm import precompute_residual_coefficients
from hyperflare_recipes.components.ergo_split_down import pack_down_neuron_major, pack_down_scales_4bit
from hyperflare_recipes.components.megamoe import MegaMoeGeometry, MegaMoeWorkspace
from hyperflare_recipes.components.megamoe_tiers import (
    CsfLayerHandle,
    MegaMoeDynamicHostTier,
    MegaMoeHostTier,
    MegaMoeLayerWeights,
    MegaMoeStaticCsfHostTier,
    MegaMoeStaticL1HostTier,
    SplitTierDownWeights,
    make_hbm_csf_control,
)
from hyperflare_recipes.components.megamoe_weights import (
    MegaMoeWeights,
    Mxfp4Planes,
    allocate_mxfp4_l1_weights,
    allocate_mxfp4_l1_weights_csf,
    allocate_mxfp4_weights,
    allocate_mxfp4_weights_csf,
    build_mxfp4_csf_from_native,
    pack_mxfp4_l1_scales_utccp,
    pack_mxfp4_planes,
    pack_shared_fp8_planes,
)
from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
from ignition.preparation.host_memory import release_unused
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.progress import phase

from .config import DSparkConfig, ErgoSM103Config, ModelConfig


def _persist(tensor: torch.Tensor, device: torch.device, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    copied = persistent_copy(tensor.contiguous().to(device))
    record_numeric_tensor(copied)
    return copied


def _persist_linear(tensor: torch.Tensor, device: torch.device, *, online_mxfp8: bool):
    """Persist a 2-D linear weight as BF16 or online-quantized SM103 MXFP8."""
    if not online_mxfp8:
        return _persist(tensor, device, dtype=torch.bfloat16)
    transient = tensor.to(dtype=torch.bfloat16, device=device).contiguous()
    quantized = quantize_bf16_linear_as_mxfp8(transient, retain_scale_rows=False)
    del transient
    record_numeric_tensor(quantized.weight.values)
    record_numeric_tensor(quantized.weight.scale_mma)
    return quantized


def _persist_linear_nvfp4(tensor: torch.Tensor, device: torch.device):
    """Quantize a 2-D BF16 linear weight to persistent SM103 NVFP4 storage for BF16-activation GEMM."""
    import flashinfer
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm.blockscaled import pack_weight

    transient = tensor.to(dtype=torch.bfloat16, device=device).contiguous()
    if transient.ndim != 2 or transient.shape[1] % 128 != 0:
        raise ValueError(f"NVFP4 linear quantization requires 2-D 128-aligned K, got {tuple(transient.shape)}")
    amax = transient.abs().amax().float().clamp(min=1e-12)
    gs_mul = persistent_copy((amax / (6.0 * 448.0)).reshape(1).to(torch.float32))
    gs_inv = (1.0 / gs_mul).reshape(1).to(torch.float32)
    q_val, q_sf = flashinfer.fp4_quantize(transient, gs_inv, sf_vec_size=16, is_sf_swizzled_layout=False)
    del transient, gs_inv
    values = persistent_copy(q_val.contiguous())
    del q_val
    swizzled = swizzle_block_scale(q_sf.view(torch.float8_e4m3fn), allocate=persistent_empty)
    del q_sf
    packed = pack_weight(
        values,
        swizzled,
        recipe="nvfp4",
        global_scale=gs_mul,
        global_scale_kind="multiplier",
        allocate=persistent_empty,
    )
    record_numeric_tensor(packed.values)
    record_numeric_tensor(packed.scale_mma)
    record_numeric_tensor(packed.global_scale)
    return packed


@weight_container((
    "attention_norm",
    "q_norm",
    "k_norm",
    "wqkv",
    "wo",
    "post_attention_norm",
    "post_attention_bc",
    "post_attention_rc",
    "ffn_norm",
    "post_ffn_norm",
    "post_ffn_bc",
    "post_ffn_rc",
    "dense_up",
    "dense_down",
    "gate_weight",
    "router_bias",
    "post_expert_norm",
    "shared_up",
    "shared_down",
    "shared_scale",
    "experts",
))
@dataclass(frozen=True)
class ErgoLayerWeights:
    """Device-resident attention, residual-norm, dense/shared FFN, and MoE router weights for one Ergo layer."""

    attention_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    wqkv: object
    wo: object
    post_attention_norm: torch.Tensor
    post_attention_bc: torch.Tensor
    post_attention_rc: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    post_ffn_bc: torch.Tensor
    post_ffn_rc: torch.Tensor
    dense_up: object | None = None
    dense_down: object | None = None
    gate_weight: torch.Tensor | None = None
    router_bias: torch.Tensor | None = None
    post_expert_norm: torch.Tensor | None = None
    shared_up: object | None = None
    shared_down: object | None = None
    shared_scale: torch.Tensor | None = None
    experts: MegaMoeLayerWeights | None = None


@weight_container(("qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class DraftLayerWeights:
    """Device-resident BF16 or MXFP8 weights for one Ergo-dspark Qwen3 decoder layer."""

    qkv: object
    output: object
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container((
    "projection",
    "hidden_norm",
    "context_kv",
    "norm",
    "layers",
    "markov_embedding",
    "markov_head",
    "confidence_head",
    "confidence_bias",
))
@dataclass(frozen=True)
class DraftWeights:
    """Device-resident BF16 or MXFP8 weights for Amazon-FMR/Ergo-dspark."""

    projection: tuple[object, ...]
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]
    markov_embedding: torch.Tensor | None = None
    markov_head: object | None = None
    confidence_head: torch.Tensor | None = None
    confidence_bias: torch.Tensor | None = None

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: DSparkConfig,
        device: torch.device,
        *,
        online_mxfp8: bool = True,
        nvfp4_mlp: bool = False,
        storage=None,
        host_embed_tokens: bool = False,
        extra_host_regions: list | None = None,
    ) -> "DraftWeights":
        path = Path(path)
        safetensors_path = path / "model.safetensors"
        if not safetensors_path.is_file():
            raise FileNotFoundError(f"Ergo-dspark weights not found at {safetensors_path}")

        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            fc_weight = f.get_tensor("fc.weight")
            num_taps = len(config.target_layers)
            tap_width = fc_weight.shape[1] // num_taps
            projection = tuple(
                _persist_linear(
                    fc_weight[:, slot * tap_width : (slot + 1) * tap_width].contiguous(),
                    device,
                    online_mxfp8=online_mxfp8,
                )
                for slot in range(num_taps)
            )
            del fc_weight
            hidden_norm = _persist(f.get_tensor("hidden_norm.weight"), device, dtype=torch.bfloat16)
            norm = _persist(f.get_tensor("norm.weight"), device, dtype=torch.bfloat16)

            layers = []
            ctx_kv_parts = []
            for idx in range(config.layers):
                p = f"layers.{idx}"
                q = f.get_tensor(f"{p}.self_attn.q_proj.weight")
                k = f.get_tensor(f"{p}.self_attn.k_proj.weight")
                v = f.get_tensor(f"{p}.self_attn.v_proj.weight")
                qkv = _persist_linear(torch.cat((q, k, v), dim=0), device, online_mxfp8=online_mxfp8)
                ctx_kv_parts.append(k)
                ctx_kv_parts.append(v)
                output = _persist_linear(f.get_tensor(f"{p}.self_attn.o_proj.weight"), device, online_mxfp8=online_mxfp8)
                q_norm = _persist(f.get_tensor(f"{p}.self_attn.q_norm.weight"), device, dtype=torch.bfloat16)
                k_norm = _persist(f.get_tensor(f"{p}.self_attn.k_norm.weight"), device, dtype=torch.bfloat16)
                in_norm = _persist(f.get_tensor(f"{p}.input_layernorm.weight"), device, dtype=torch.bfloat16)
                post_norm = _persist(f.get_tensor(f"{p}.post_attention_layernorm.weight"), device, dtype=torch.bfloat16)
                gate = f.get_tensor(f"{p}.mlp.gate_proj.weight")
                up = f.get_tensor(f"{p}.mlp.up_proj.weight")
                if nvfp4_mlp:
                    gate_up = _persist_linear_nvfp4(torch.cat((gate, up), dim=0), device)
                    down = _persist_linear_nvfp4(f.get_tensor(f"{p}.mlp.down_proj.weight"), device)
                else:
                    gate_up = _persist_linear(torch.cat((gate, up), dim=0), device, online_mxfp8=online_mxfp8)
                    down = _persist_linear(f.get_tensor(f"{p}.mlp.down_proj.weight"), device, online_mxfp8=online_mxfp8)
                layers.append(
                    DraftLayerWeights(
                        qkv=qkv,
                        output=output,
                        query_norm=q_norm,
                        key_norm=k_norm,
                        input_norm=in_norm,
                        post_attention_norm=post_norm,
                        mlp=MLPWeights(gate_up, down),
                    )
                )
            context_kv = _persist_linear(torch.cat(ctx_kv_parts, dim=0), device, online_mxfp8=online_mxfp8)

            keys = set(f.keys())
            if "markov_head.markov_w1.weight" in keys:
                raw_markov_emb = f.get_tensor("markov_head.markov_w1.weight").to(torch.bfloat16).contiguous()
                if host_embed_tokens and storage is not None:
                    region = storage.host_allocate(
                        "dspark.markov_embedding", (raw_markov_emb.numel(),), torch.bfloat16
                    )
                    region.host_view.copy_(raw_markov_emb.reshape(-1))
                    markov_emb = region.device_view.view(raw_markov_emb.shape)
                    record_numeric_tensor(markov_emb)
                    if extra_host_regions is not None:
                        extra_host_regions.append(region)
                else:
                    markov_emb = _persist(raw_markov_emb, device, dtype=torch.bfloat16)
                del raw_markov_emb
            else:
                markov_emb = None
            if "markov_head.markov_w2.weight" in keys:
                raw_markov = f.get_tensor("markov_head.markov_w2.weight")
                if online_mxfp8:
                    tmp_markov = raw_markov.to(dtype=torch.bfloat16, device=device).contiguous()
                    markov_head = fp8_markov_head(tmp_markov)
                    del tmp_markov
                    record_numeric_tensor(markov_head.values)
                    record_numeric_tensor(markov_head.scale)
                else:
                    markov_head = _persist(raw_markov, device, dtype=torch.bfloat16)
                del raw_markov
            else:
                markov_head = None
            conf_head = (
                _persist(f.get_tensor("confidence_head.proj.weight"), device, dtype=torch.bfloat16)
                if "confidence_head.proj.weight" in keys
                else None
            )
            conf_bias = (
                _persist(f.get_tensor("confidence_head.proj.bias"), device, dtype=torch.float32)
                if "confidence_head.proj.bias" in keys
                else None
            )

        return cls(
            projection=projection,
            hidden_norm=hidden_norm,
            context_kv=context_kv,
            norm=norm,
            layers=tuple(layers),
            markov_embedding=markov_emb,
            markov_head=markov_head,
            confidence_head=conf_head,
            confidence_bias=conf_bias,
        )


@weight_container(("embedding", "norm", "head", "layers", "draft"))
@dataclass(frozen=True)
class ModelWeights:
    """Loaded Ergo target weights, tiered MXFP4 experts, Grace owners, and optional DSpark draft."""

    config: ModelConfig
    shard: TensorParallelShard
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[ErgoLayerWeights, ...]
    workspace: MegaMoeWorkspace | None
    mover: object | None
    extra_host_regions: tuple
    allocated_bytes: int
    mapped_host_bytes: int
    draft: DraftWeights | None = None

    def close_host_regions(self) -> None:
        """Stop the persistent GPU mover and release mapped Grace host weight regions."""
        if self.mover is not None:
            self.mover.close()
        for layer in self.layers:
            if layer.experts is not None:
                if layer.experts.host_tier is not None:
                    for region in layer.experts.host_tier.regions:
                        region.close()
                if layer.experts.split_down is not None and layer.experts.split_down.host_region is not None:
                    layer.experts.split_down.host_region.close()
        for region in self.extra_host_regions:
            region.close()

    @classmethod
    @torch.no_grad()
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        sm103: ErgoSM103Config,
        max_capacity: int,
        moe_capacity: int | None = None,
        kernel_cache: Path,
        storage=None,
        draft_checkpoint: str | Path | None = None,
        dspark: bool = False,
        progress=None,
        max_layers: int | None = None,
    ) -> "ModelWeights":
        """Load Ergo shard-by-shard into HBM and Grace HOST_NUMA tiers."""
        snapshot = Path(snapshot).resolve()
        config = ModelConfig.load(snapshot, draft_checkpoint=draft_checkpoint if dspark else None)
        num_layers = config.layers if max_layers is None else min(max_layers, config.layers)
        if max_layers is None:
            sm103.validate_model(config)
        shard = TensorParallelShard(0, 1)

        index_path = snapshot / "model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text())["weight_map"]
        placements = dict(sm103.placements)
        extra_host_regions = []
        mapped_host_bytes = 0
        before_bytes = torch.cuda.memory_allocated(device)

        def read_tensor(key: str, opened: dict) -> torch.Tensor:
            shard_name = weight_map[key]
            handle = opened.get(shard_name)
            if handle is None:
                handle = safe_open(snapshot / shard_name, framework="pt", device="cpu")
                opened[shard_name] = handle
            return handle.get_tensor(key)

        # 1. Load embeddings (BF16), final norm (FP32), and output head (MXFP8 or BF16) from shard 1.
        with phase(progress, "Load Ergo embeddings and output head"):
            opened = {}
            try:
                emb_cpu = read_tensor("tok_embeddings.weight", opened).to(torch.bfloat16).contiguous()
                if sm103.host_embed_tokens and storage is not None:
                    region = storage.host_allocate(
                        "tok_embeddings.weight", (emb_cpu.numel(),), torch.bfloat16
                    )
                    region.host_view.copy_(emb_cpu.reshape(-1))
                    embedding = region.device_view.view(emb_cpu.shape)
                    record_numeric_tensor(embedding)
                    extra_host_regions.append(region)
                    mapped_host_bytes += emb_cpu.numel() * torch.bfloat16.itemsize
                else:
                    embedding = _persist(emb_cpu, device, dtype=torch.bfloat16)
                del emb_cpu
                norm = _persist(read_tensor("norm.weight", opened), device, dtype=torch.float32)
                raw_head = read_tensor("output.weight", opened)
                if sm103.online_mxfp8:
                    tmp_head = raw_head.to(dtype=torch.bfloat16, device=device).contiguous()
                    head = mxfp8_draft_head(tmp_head)
                    del tmp_head
                    record_numeric_tensor(head.weight.values)
                    record_numeric_tensor(head.weight.scale_mma)
                else:
                    head = _persist(raw_head, device, dtype=torch.bfloat16)
                del raw_head
            finally:
                opened.clear()
            gc.collect()
            release_unused()
            torch.cuda.empty_cache()

        # 2. Allocate shared MegaMoE workspace once for all MoE layers.
        has_moe = any(config.is_moe_layer(i) for i in range(num_layers))
        workspace = None
        if has_moe:
            if sm103.split_tier:
                from .ffn import MOE_MAX_CHUNK_TOKENS

                ws_capacity = (
                    min(max_capacity, MOE_MAX_CHUNK_TOKENS) if moe_capacity is None else moe_capacity
                )
                geometry = MegaMoeGeometry(
                    experts=config.num_experts,
                    capacity=ws_capacity,
                    top_k=config.top_k,
                    hidden=config.hidden_size,
                    intermediate=config.moe_intermediate_size,
                    shared_experts=0,
                    activation="relu2",
                    with_post_norm=False,
                    tiled_weights=True,
                    l1_only_sparse=True,
                )
            else:
                shared_experts = config.shared_intermediate_size // config.moe_intermediate_size
                geometry = MegaMoeGeometry(
                    experts=config.num_experts,
                    capacity=max_capacity,
                    top_k=config.top_k,
                    hidden=config.hidden_size,
                    intermediate=config.moe_intermediate_size,
                    shared_experts=shared_experts,
                    activation="relu2",
                    with_post_norm=True,
                    tiled_weights=True,
                )
            workspace = MegaMoeWorkspace(geometry, device=device, kernel_cache=kernel_cache)

        # 3. Load layers 0..num_layers-1 one shard at a time.
        layers = []
        dynamic_layers = []
        with phase(progress, "Load Ergo decoder layers", total=num_layers) as stage:
            for layer_idx in range(num_layers):
                p = f"layers.{layer_idx}"
                opened = {}
                try:
                    attn_norm = _persist(read_tensor(f"{p}.attention_norm.weight", opened), device, dtype=torch.float32)
                    q_norm = _persist(read_tensor(f"{p}.attention.q_norm.weight", opened), device, dtype=torch.float32)
                    k_norm = _persist(read_tensor(f"{p}.attention.k_norm.weight", opened), device, dtype=torch.float32)
                    wqkv = _persist_linear(
                        read_tensor(f"{p}.attention.wqkv.weight", opened), device, online_mxfp8=sm103.online_mxfp8
                    )
                    wo = _persist_linear(
                        read_tensor(f"{p}.attention.wo.weight", opened), device, online_mxfp8=sm103.online_mxfp8
                    )
                    post_attn_norm = _persist(read_tensor(f"{p}.post_attention_norm.weight", opened), device, dtype=torch.float32)
                    attn_bc, attn_rc = precompute_residual_coefficients(
                        read_tensor(f"{p}.post_attention_residual.scale", opened)
                    )
                    attn_bc = _persist(attn_bc, device, dtype=torch.float32)
                    attn_rc = _persist(attn_rc, device, dtype=torch.float32)
                    ffn_norm = _persist(read_tensor(f"{p}.ffn_norm.weight", opened), device, dtype=torch.float32)
                    post_ffn_norm = _persist(read_tensor(f"{p}.post_ffn_norm.weight", opened), device, dtype=torch.float32)
                    ffn_bc, ffn_rc = precompute_residual_coefficients(
                        read_tensor(f"{p}.post_ffn_residual.scale", opened)
                    )
                    ffn_bc = _persist(ffn_bc, device, dtype=torch.float32)
                    ffn_rc = _persist(ffn_rc, device, dtype=torch.float32)

                    if not config.is_moe_layer(layer_idx):
                        dense_up = _persist_linear(
                            read_tensor(f"{p}.feed_forward.up.weight", opened), device, online_mxfp8=sm103.online_mxfp8
                        )
                        dense_down = _persist_linear(
                            read_tensor(f"{p}.feed_forward.down.weight", opened), device, online_mxfp8=sm103.online_mxfp8
                        )
                        layers.append(
                            ErgoLayerWeights(
                                attention_norm=attn_norm,
                                q_norm=q_norm,
                                k_norm=k_norm,
                                wqkv=wqkv,
                                wo=wo,
                                post_attention_norm=post_attn_norm,
                                post_attention_bc=attn_bc,
                                post_attention_rc=attn_rc,
                                ffn_norm=ffn_norm,
                                post_ffn_norm=post_ffn_norm,
                                post_ffn_bc=ffn_bc,
                                post_ffn_rc=ffn_rc,
                                dense_up=dense_up,
                                dense_down=dense_down,
                            )
                        )
                    else:
                        ffn_name = f"{p}.feed_forward"
                        placement = placements[ffn_name]
                        # gate_kernel, shared_up_proj, and shared_down_proj are stored [in, out] in Ergo checkpoints.
                        gate_w = _persist(
                            read_tensor(f"{ffn_name}.gate_kernel", opened).T, device, dtype=torch.bfloat16
                        )
                        router_bias = _persist(
                            read_tensor(f"{ffn_name}.router_bias", opened), device, dtype=torch.float32
                        )
                        shared_up_cpu = read_tensor(f"{ffn_name}.shared_up_proj", opened).T.contiguous()
                        shared_down_cpu = read_tensor(f"{ffn_name}.shared_down_proj", opened).T.contiguous()
                        shared_scale_cpu = read_tensor(f"{ffn_name}.shared_expert_output_norm.scale", opened).to(torch.float32)
                        shared_scale = _persist(shared_scale_cpu, device, dtype=torch.float32)
                        if sm103.split_tier:
                            if sm103.nvfp4_shared:
                                shared_up_w = _persist_linear_nvfp4(shared_up_cpu, device)
                                shared_down_w = _persist_linear_nvfp4(shared_down_cpu, device)
                            else:
                                shared_up_w = _persist_linear(shared_up_cpu, device, online_mxfp8=sm103.online_mxfp8)
                                shared_down_w = _persist_linear(shared_down_cpu, device, online_mxfp8=sm103.online_mxfp8)
                            shared_packed = None
                        else:
                            shared_up_w = None
                            shared_down_w = None
                            shared_packed = _pack_shared_relu2_fp8(shared_up_cpu, shared_down_cpu, device)
                        del shared_up_cpu, shared_down_cpu
                        post_norm_cpu = read_tensor(f"{ffn_name}.expert_output_norm.scale", opened).to(torch.float32)
                        up_w_cpu = read_tensor(f"{ffn_name}.up_proj", opened).contiguous()
                        up_s_cpu = read_tensor(f"{ffn_name}.up_proj_scale", opened).contiguous()
                        down_w_cpu = read_tensor(f"{ffn_name}.down_proj", opened).contiguous()
                        down_s_cpu = read_tensor(f"{ffn_name}.down_proj_scale", opened).contiguous()

                        experts_w, post_norm_w, layer_host_bytes = _load_moe_layer(
                            ffn_name=ffn_name,
                            placement=placement,
                            sm103=sm103,
                            workspace=workspace,
                            storage=storage,
                            device=device,
                            up_w_cpu=up_w_cpu,
                            up_s_cpu=up_s_cpu,
                            down_w_cpu=down_w_cpu,
                            down_s_cpu=down_s_cpu,
                            post_norm_cpu=post_norm_cpu,
                            shared_scale_cpu=shared_scale_cpu,
                            shared_packed=shared_packed,
                            dynamic_layers=dynamic_layers,
                        )
                        mapped_host_bytes += layer_host_bytes
                        del post_norm_cpu, shared_scale_cpu, up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu

                        layers.append(
                            ErgoLayerWeights(
                                attention_norm=attn_norm,
                                q_norm=q_norm,
                                k_norm=k_norm,
                                wqkv=wqkv,
                                wo=wo,
                                post_attention_norm=post_attn_norm,
                                post_attention_bc=attn_bc,
                                post_attention_rc=attn_rc,
                                ffn_norm=ffn_norm,
                                post_ffn_norm=post_ffn_norm,
                                post_ffn_bc=ffn_bc,
                                post_ffn_rc=ffn_rc,
                                gate_weight=gate_w,
                                router_bias=router_bias,
                                post_expert_norm=post_norm_w,
                                shared_up=shared_up_w,
                                shared_down=shared_down_w,
                                shared_scale=shared_scale,
                                experts=experts_w,
                            )
                        )
                finally:
                    opened.clear()
                gc.collect()
                release_unused()
                if (layer_idx + 1) % 16 == 0:
                    torch.cuda.empty_cache()
                stage.update(advance=1)
        torch.cuda.empty_cache()

        mover = None
        if dynamic_layers:
            from hyperflare_recipes.components.sm103_expert_mover import SM103ExpertMoverRuntime

            mover = SM103ExpertMoverRuntime(
                dynamic_layers,
                storage=storage,
                kernel_cache=kernel_cache,
                worker_sm_count=sm103.dynamic_mover.worker_sm_count,
                queue_capacity=sm103.dynamic_mover.queue_capacity,
            )
            mover.attach_predictors(sm103.dynamic_mover.predictor_config())

        draft = None
        if dspark and config.draft is not None:
            draft_path = Path(draft_checkpoint) if draft_checkpoint is not None else (snapshot / "dspark")
            before_host = len(extra_host_regions)
            with phase(progress, "Load Ergo-dspark draft weights"):
                draft = DraftWeights.load(
                    draft_path,
                    config.draft,
                    device,
                    online_mxfp8=sm103.online_mxfp8,
                    nvfp4_mlp=sm103.nvfp4_dspark_mlp,
                    storage=storage,
                    host_embed_tokens=sm103.host_embed_tokens,
                    extra_host_regions=extra_host_regions,
                )
            for region in extra_host_regions[before_host:]:
                mapped_host_bytes += region.host_view.nbytes

        allocated_bytes = max(0, torch.cuda.memory_allocated(device) - before_bytes)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers),
            workspace=workspace,
            mover=mover,
            extra_host_regions=tuple(extra_host_regions),
            allocated_bytes=allocated_bytes,
            mapped_host_bytes=mapped_host_bytes,
            draft=draft,
        )


def _pack_shared_relu2_fp8(up_cpu: torch.Tensor, down_cpu: torch.Tensor, device: torch.device) -> MegaMoeWeights:
    """Quantize BF16 non-gated ReLU2 shared expert weights to MegaMoE FP8 UTCCP planes."""
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch

    up_gpu = up_cpu.to(dtype=torch.bfloat16, device=device).contiguous()
    q_up = quantize_mxfp8_rows_torch(up_gpu)
    w13 = q_up.values.contiguous()
    s13 = q_up.scale_rows.view(torch.uint8).reshape(up_gpu.shape[0], up_gpu.shape[1] // 32).contiguous()
    del up_gpu, q_up

    dn_gpu = down_cpu.to(dtype=torch.bfloat16, device=device).contiguous()
    q_dn = quantize_mxfp8_rows_torch(dn_gpu)
    w2 = q_dn.values.contiguous()
    s2 = q_dn.scale_rows.view(torch.uint8).reshape(dn_gpu.shape[0], dn_gpu.shape[1] // 32).contiguous()
    del dn_gpu, q_dn

    packed = pack_shared_fp8_planes(Mxfp4Planes(w13, s13, w2, s2), gated=False)
    del w13, s13, w2, s2
    for t in (*packed.gate_up, *packed.down):
        record_numeric_tensor(t)
    return packed


def _tile_fp4_8k(weight_u8: torch.Tensor) -> torch.Tensor:
    """Permute [E, N, K//2] packed FP4 weights into contiguous 8 KiB (128x64B) TMA tile order."""
    e, n, half_k = weight_u8.shape
    return (
        weight_u8.view(e, n // 128, 128, half_k // 64, 64)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(e, n, half_k)
    )


def _load_moe_layer(
    *,
    ffn_name: str,
    placement,
    sm103: ErgoSM103Config,
    workspace: MegaMoeWorkspace,
    storage,
    device: torch.device,
    up_w_cpu: torch.Tensor,
    up_s_cpu: torch.Tensor,
    down_w_cpu: torch.Tensor,
    down_s_cpu: torch.Tensor,
    post_norm_cpu: torch.Tensor,
    shared_scale_cpu: torch.Tensor,
    shared_packed: MegaMoeWeights | None,
    dynamic_layers: list,
) -> tuple[MegaMoeLayerWeights, torch.Tensor | None, int]:
    """Load one Ergo MoE layer into HBM/Grace tiers with optional split-tier sparse down_proj or inline 1-bit CSF."""
    g = workspace.geometry
    experts = g.experts
    use_dynamic = sm103.dynamic_mover is not None and bool(placement.host)
    use_csf = bool(sm103.inline_csf)
    mapped_bytes = 0

    if sm103.split_tier:
        physical = placement.host + placement.hbm
        order_t = torch.tensor(physical, dtype=torch.long)
        mapping = [0] * experts
        for internal_idx, canonical in enumerate(physical):
            mapping[canonical] = internal_idx
        expert_map = persistent_copy(torch.tensor(mapping, dtype=torch.int32, device=device))
        record_numeric_tensor(expert_map)

        up_w_tiled = _tile_fp4_8k(up_w_cpu) if g.tiled_weights else up_w_cpu
        csf_scales = csf_desc = csf_handle = None
        if use_csf:
            csf_scales, csf_desc = build_mxfp4_csf_from_native(
                up_s_cpu[order_t].view(torch.uint8).numpy(),
                None,
                hidden_size=g.hidden,
                intermediate_size=g.intermediate,
                device=device,
                gated=False,
                l1_only=True,
            )

            if placement.host:
                if storage is None:
                    raise ValueError("split-tier Grace host storage requires core storage")
                tier = MegaMoeStaticCsfHostTier(
                    g,
                    rows=len(placement.host),
                    storage=storage,
                    name=ffn_name,
                    csf_desc=csf_desc,
                    host_lane_clusters=sm103.host_lane_clusters,
                )
                host_idx = torch.tensor(placement.host, dtype=torch.long)
                tier.cpu_weights.gate_up[0].copy_(up_w_tiled[host_idx].view(torch.int8))
                mapped_bytes += sum(r.host_view.nbytes for r in tier.regions)
                csf_handle = CsfLayerHandle(csf_desc, None)
            else:
                tier = None
                csf_ctrl = make_hbm_csf_control(experts, csf_desc, device=device)
                csf_handle = CsfLayerHandle(csf_desc, csf_ctrl)

            routed = allocate_mxfp4_l1_weights_csf(
                len(placement.hbm),
                g.hidden,
                g.intermediate,
                device=device,
                gated=False,
                w2_placeholder=workspace.w2_placeholder,
            )
            hbm_idx = torch.tensor(placement.hbm, dtype=torch.long)
            routed.gate_up[0].copy_(up_w_tiled[hbm_idx].view(torch.int8))
        else:
            batch_sf = 64
            if placement.host:
                if storage is None:
                    raise ValueError("split-tier Grace host storage requires core storage")
                tier = MegaMoeStaticL1HostTier(
                    g,
                    rows=len(placement.host),
                    storage=storage,
                    name=ffn_name,
                    host_lane_clusters=sm103.host_lane_clusters,
                )
                host_idx = torch.tensor(placement.host, dtype=torch.long)
                tier.cpu_weights.gate_up[0].copy_(up_w_tiled[host_idx].view(torch.int8))
                for start in range(0, len(placement.host), batch_sf):
                    stop = min(start + batch_sf, len(placement.host))
                    sf_gpu = pack_mxfp4_l1_scales_utccp(up_s_cpu[host_idx[start:stop]].view(torch.uint8).to(device))
                    tier.cpu_weights.gate_up[1][start:stop].transpose(1, 2).copy_(sf_gpu.transpose(1, 2).cpu())
                    del sf_gpu
                mapped_bytes += sum(r.host_view.nbytes for r in tier.regions)
            else:
                tier = None

            routed = allocate_mxfp4_l1_weights(
                len(placement.hbm),
                g.hidden,
                g.intermediate,
                device=device,
                gated=False,
                w2_placeholder=workspace.w2_placeholder,
            )
            hbm_idx = torch.tensor(placement.hbm, dtype=torch.long)
            routed.gate_up[0].copy_(up_w_tiled[hbm_idx].view(torch.int8))
            for start in range(0, len(placement.hbm), batch_sf):
                stop = min(start + batch_sf, len(placement.hbm))
                sf_gpu = pack_mxfp4_l1_scales_utccp(up_s_cpu[hbm_idx[start:stop]].view(torch.uint8).to(device))
                routed.gate_up[1][start:stop].transpose(1, 2).copy_(sf_gpu.transpose(1, 2))
                del sf_gpu
        del up_w_tiled

        # Split-tier down_proj: hottest hbm_down experts live in HBM (tail of placement.hbm), rest in Grace.
        hbm_down = min(sm103.hbm_down_for(ffn_name), len(placement.hbm))
        down_host_count = experts - hbm_down
        down_hbm_canonical = placement.hbm[-hbm_down:] if hbm_down > 0 else ()
        down_host_canonical = physical[:down_host_count]

        slot_map = [-(i + 1) if i < down_host_count else (i - down_host_count) for i in range(experts)]
        down_slot_map = persistent_copy(torch.tensor(slot_map, dtype=torch.int32, device=device))

        batch_e = 32
        if hbm_down > 0:
            w_hbm = persistent_empty((hbm_down, g.intermediate, g.hidden // 2), torch.uint8, device)
            for start in range(0, hbm_down, batch_e):
                stop = min(start + batch_e, hbm_down)
                idx = torch.tensor(down_hbm_canonical[start:stop], dtype=torch.long)
                src_gpu = down_w_cpu[idx].view(torch.uint8).to(device)
                pack_down_neuron_major(src_gpu, out=w_hbm[start:stop])
                del src_gpu
        else:
            w_hbm = persistent_zeros((0,), torch.uint8, device)

        if down_host_count > 0:
            if storage is None:
                raise ValueError("split-tier Grace down_proj storage requires core storage")
            down_host_region = storage.host_allocate(
                f"{ffn_name}.down_host",
                (down_host_count * g.intermediate * (g.hidden // 2),),
                torch.uint8,
            )
            mapped_bytes += down_host_region.host_view.nbytes
            w_host_cpu = down_host_region.host_view.view(down_host_count, g.intermediate, g.hidden // 2)
            w_host = down_host_region.device_view.view(down_host_count, g.intermediate, g.hidden // 2)
            tmp_pack = torch.empty((min(batch_e, down_host_count), g.intermediate, g.hidden // 2), dtype=torch.uint8, device=device)
            for start in range(0, down_host_count, batch_e):
                stop = min(start + batch_e, down_host_count)
                cnt = stop - start
                idx = torch.tensor(down_host_canonical[start:stop], dtype=torch.long)
                src_gpu = down_w_cpu[idx].view(torch.uint8).to(device)
                pack_down_neuron_major(src_gpu, out=tmp_pack[:cnt])
                w_host_cpu[start:stop].copy_(tmp_pack[:cnt].cpu())
                del src_gpu
            del tmp_pack
        else:
            down_host_region = None
            w_host = persistent_zeros((1, g.intermediate, g.hidden // 2), torch.uint8, device)

        s_base = persistent_empty((experts, g.intermediate // 32), torch.uint8, device)
        s_delta = persistent_empty((experts, g.intermediate // 32, g.hidden // 2), torch.uint8, device)
        for start in range(0, experts, batch_e):
            stop = min(start + batch_e, experts)
            idx = order_t[start:stop]
            src_s = down_s_cpu[idx].view(torch.uint8).to(device)
            pack_down_scales_4bit(src_s, s_base=s_base[start:stop], s_delta=s_delta[start:stop])
            del src_s

        post_norm_bf16 = _persist(post_norm_cpu[order_t], device, dtype=torch.bfloat16)
        for tensor in (w_hbm, w_host, down_slot_map, s_base, s_delta, post_norm_bf16):
            if tensor.numel() > 0:
                record_numeric_tensor(tensor)

        split_down = SplitTierDownWeights(
            w_hbm=w_hbm,
            w_host=w_host,
            down_slot_map=down_slot_map,
            s_base=s_base,
            s_delta=s_delta,
            post_norm_bf16=post_norm_bf16,
            host_region=down_host_region,
        )
        return (
            MegaMoeLayerWeights(
                routed=routed,
                shared=None,
                workspace=workspace,
                host_tier=tier,
                expert_map=expert_map,
                host_experts=placement.host,
                hbm_experts=placement.hbm,
                csf_scales=csf_scales,
                csf_handle=csf_handle,
                split_down=split_down,
            ),
            None,
            mapped_bytes,
        )

    if g.tiled_weights:
        up_w_cpu = _tile_fp4_8k(up_w_cpu)
        down_w_cpu = _tile_fp4_8k(down_w_cpu)

    if use_dynamic:
        if storage is None:
            raise ValueError("dynamic Grace tiering requires core storage")
        host_experts = placement.host
        host_set = set(host_experts)
        pinned_experts = tuple(e for e in placement.hbm if e not in host_set)
        overlapped_hbm = tuple(e for e in placement.hbm if e in host_set)
        internal_order = host_experts + pinned_experts
        canonical_to_internal = [0] * experts
        for internal_idx, canonical in enumerate(internal_order):
            canonical_to_internal[canonical] = internal_idx
        initial_hbm_canonical = pinned_experts + overlapped_hbm
        initial_hbm_internal = tuple(canonical_to_internal[e] for e in initial_hbm_canonical)
        hbm_slots = len(placement.hbm) + sm103.dynamic_mover.spare_slots

        order_t = torch.tensor(internal_order, dtype=torch.long)
        post_norm_w = _persist(
            torch.cat((post_norm_cpu[order_t], shared_scale_cpu.unsqueeze(0)), dim=0),
            device,
            dtype=torch.float32,
        )

        csf_scales = csf_desc = csf_handle = None
        if use_csf:
            csf_scales, csf_desc = build_mxfp4_csf_from_native(
                up_s_cpu[order_t].view(torch.uint8).numpy(),
                down_s_cpu[order_t].view(torch.uint8).numpy(),
                hidden_size=g.hidden,
                intermediate_size=g.intermediate,
                device=device,
                gated=False,
            )
            csf_handle = CsfLayerHandle(csf_desc, None)

        tier = MegaMoeDynamicHostTier(
            g,
            hbm_slots=hbm_slots,
            initial_hbm_experts=initial_hbm_internal,
            storage=storage,
            name=ffn_name,
            host_experts=len(host_experts),
            host_lane_clusters=sm103.host_lane_clusters,
            csf_desc=csf_desc,
        )
        mapped_bytes = sum(r.host_view.nbytes for r in tier.regions)

        host_idx = torch.tensor(host_experts, dtype=torch.long)
        if use_csf:
            tier.cpu_weights.gate_up[0].copy_(up_w_cpu[host_idx].view(torch.int8))
            tier.cpu_weights.down[0].copy_(down_w_cpu[host_idx].view(torch.int8))
            routed = allocate_mxfp4_weights_csf(hbm_slots, g.hidden, g.intermediate, device=device, gated=False)
            n_pinned = len(pinned_experts)
            if n_pinned > 0:
                pin_idx = torch.tensor(pinned_experts, dtype=torch.long)
                routed.gate_up[0][:n_pinned].copy_(up_w_cpu[pin_idx].view(torch.int8))
                routed.down[0][:n_pinned].copy_(down_w_cpu[pin_idx].view(torch.int8))
            for offset, canonical in enumerate(overlapped_hbm):
                internal_row = canonical_to_internal[canonical]
                routed.gate_up[0][n_pinned + offset].copy_(tier.host_views[0][internal_row].to(device))
                routed.down[0][n_pinned + offset].copy_(tier.host_views[2][internal_row].to(device))
            routed.gate_up[0][len(placement.hbm):].zero_()
            routed.down[0][len(placement.hbm):].zero_()
        else:
            packed_host = _pack_native_batches(
                up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu, host_experts, device=device
            )
            tier.copy_weights(packed_host)
            del packed_host
            routed = allocate_mxfp4_weights(hbm_slots, g.hidden, g.intermediate, device=device, gated=False)
            n_pinned = len(pinned_experts)
            if n_pinned > 0:
                packed_pin = _pack_native_batches(
                    up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu, pinned_experts, device=device
                )
                for dst, src in zip((*routed.gate_up, *routed.down), (*packed_pin.gate_up, *packed_pin.down)):
                    dst[:n_pinned].copy_(src)
                del packed_pin
            for dst, src_cpu in zip((*routed.gate_up, *routed.down), tier.host_views):
                for offset, canonical in enumerate(overlapped_hbm):
                    dst[n_pinned + offset].copy_(src_cpu[canonical_to_internal[canonical]].to(device))
                dst[len(placement.hbm):].zero_()

        expert_map = persistent_copy(torch.tensor(canonical_to_internal, dtype=torch.int32, device=device))
        record_numeric_tensor(expert_map)
        layer_w = MegaMoeLayerWeights(
            routed=routed,
            shared=shared_packed,
            workspace=workspace,
            host_tier=tier,
            expert_map=expert_map,
            host_experts=host_experts,
            hbm_experts=initial_hbm_canonical,
            csf_scales=csf_scales,
            csf_handle=csf_handle,
        )
        dynamic_layers.append((tier, routed))
        return layer_w, post_norm_w, mapped_bytes

    if not placement.host:
        # All-HBM layer (inline 1-bit CSF or native UE8M0).
        order = placement.hbm
        order_t = torch.tensor(order, dtype=torch.long)
        post_norm_w = _persist(
            torch.cat((post_norm_cpu[order_t], shared_scale_cpu.unsqueeze(0)), dim=0),
            device,
            dtype=torch.float32,
        )
        mapping = [0] * experts
        for row, canonical in enumerate(order):
            mapping[canonical] = row
        expert_map = persistent_copy(torch.tensor(mapping, dtype=torch.int32, device=device))
        record_numeric_tensor(expert_map)

        if use_csf:
            csf_scales, csf_desc = build_mxfp4_csf_from_native(
                up_s_cpu[order_t].view(torch.uint8).numpy(),
                down_s_cpu[order_t].view(torch.uint8).numpy(),
                hidden_size=g.hidden,
                intermediate_size=g.intermediate,
                device=device,
                gated=False,
            )
            routed = allocate_mxfp4_weights_csf(len(order), g.hidden, g.intermediate, device=device, gated=False)
            routed.gate_up[0].copy_(up_w_cpu[order_t].view(torch.int8))
            routed.down[0].copy_(down_w_cpu[order_t].view(torch.int8))
            csf_ctrl = make_hbm_csf_control(experts, csf_desc, device=device)
            return (
                MegaMoeLayerWeights(
                    routed=routed,
                    shared=shared_packed,
                    workspace=workspace,
                    host_tier=None,
                    expert_map=expert_map,
                    host_experts=(),
                    hbm_experts=order,
                    csf_scales=csf_scales,
                    csf_handle=CsfLayerHandle(csf_desc, csf_ctrl),
                ),
                post_norm_w,
                0,
            )

        routed = allocate_mxfp4_weights(len(order), g.hidden, g.intermediate, device=device, gated=False)
        packed = _pack_native_batches(up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu, order, device=device)
        for dst, src in zip((*routed.gate_up, *routed.down), (*packed.gate_up, *packed.down)):
            dst.copy_(src)
        del packed
        return (
            MegaMoeLayerWeights(
                routed=routed,
                shared=shared_packed,
                workspace=workspace,
                host_tier=None,
                expert_map=expert_map,
                host_experts=(),
                hbm_experts=order,
            ),
            post_norm_w,
            0,
        )

    # Static host-first + HBM split without dynamic mover.
    if storage is None:
        raise ValueError("static Grace host tiering requires core storage")
    physical = placement.host + placement.hbm
    order_t = torch.tensor(physical, dtype=torch.long)
    post_norm_w = _persist(
        torch.cat((post_norm_cpu[order_t], shared_scale_cpu.unsqueeze(0)), dim=0),
        device,
        dtype=torch.float32,
    )
    mapping = [0] * experts
    for row, canonical in enumerate(physical):
        mapping[canonical] = row
    expert_map = persistent_copy(torch.tensor(mapping, dtype=torch.int32, device=device))
    record_numeric_tensor(expert_map)

    tier = MegaMoeHostTier(
        g,
        rows=len(placement.host),
        storage=storage,
        name=ffn_name,
        host_lane_clusters=sm103.host_lane_clusters,
    )
    mapped_bytes = sum(r.host_view.nbytes for r in tier.regions)
    packed_host = _pack_native_batches(up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu, placement.host, device=device)
    tier.copy_weights(packed_host)
    del packed_host
    routed = allocate_mxfp4_weights(len(placement.hbm), g.hidden, g.intermediate, device=device, gated=False)
    packed_hbm = _pack_native_batches(up_w_cpu, up_s_cpu, down_w_cpu, down_s_cpu, placement.hbm, device=device)
    for dst, src in zip((*routed.gate_up, *routed.down), (*packed_hbm.gate_up, *packed_hbm.down)):
        dst.copy_(src)
    del packed_hbm
    return (
        MegaMoeLayerWeights(
            routed=routed,
            shared=shared_packed,
            workspace=workspace,
            host_tier=tier,
            expert_map=expert_map,
            host_experts=placement.host,
            hbm_experts=placement.hbm,
        ),
        post_norm_w,
        mapped_bytes,
    )


def _pack_native_batches(
    up_w_cpu: torch.Tensor,
    up_s_cpu: torch.Tensor,
    down_w_cpu: torch.Tensor,
    down_s_cpu: torch.Tensor,
    expert_ids: tuple[int, ...],
    *,
    device: torch.device,
    batch_size: int = 16,
) -> MegaMoeWeights:
    """Transform native non-gated MXFP4 planes in bounded GPU batches into CPU tensors."""
    count = len(expert_ids)
    hidden = up_w_cpu.shape[2] * 2
    intermediate = up_w_cpu.shape[1]
    out_w1 = torch.empty((count, intermediate, hidden // 2), dtype=torch.int8)
    out_s1 = torch.empty_strided((count, intermediate, hidden // 128), (intermediate * (hidden // 128), 1, intermediate), dtype=torch.int32)
    out_w2 = torch.empty((count, hidden, intermediate // 2), dtype=torch.int8)
    out_s2 = torch.empty_strided((count, hidden, intermediate // 128), (hidden * (intermediate // 128), 1, hidden), dtype=torch.int32)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        idx = torch.tensor(expert_ids[start:stop], dtype=torch.long)
        planes = Mxfp4Planes(
            w13=up_w_cpu[idx].view(torch.uint8).to(device),
            s13=up_s_cpu[idx].view(torch.uint8).to(device),
            w2=down_w_cpu[idx].view(torch.uint8).to(device),
            s2=down_s_cpu[idx].view(torch.uint8).to(device),
        )
        packed = pack_mxfp4_planes(planes, temporary=True, gated=False)
        out_w1[start:stop].copy_(packed.gate_up[0].cpu())
        out_s1[start:stop].copy_(packed.gate_up[1].cpu())
        out_w2[start:stop].copy_(packed.down[0].cpu())
        out_s2[start:stop].copy_(packed.down[1].cpu())
        del planes, packed
    return MegaMoeWeights((out_w1, out_s1), (out_w2, out_s2))

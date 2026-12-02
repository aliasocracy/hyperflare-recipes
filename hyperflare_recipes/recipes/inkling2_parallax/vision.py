# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native SM103 23-layer BF16 vision encoder and spatial-merge projector for Inkling-2 Parallax."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

FEATURES = 16384
PATCH_CAPACITIES = (64, 256, 1024, 4096, 16384, 65536)


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor
    num_features: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device: torch.device) -> VisionMetadata:
        if patches <= 0 or patches % 4 or images != 1:
            raise ValueError("Inkling2 vision requires one image and a positive patch capacity divisible by four")
        return cls(
            torch.zeros((patches + 1, 2), dtype=torch.int64, device=device),
            torch.zeros((patches, 4), dtype=torch.int64, device=device),
            torch.zeros((patches, 4), dtype=torch.float32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        patches = max(PATCH_CAPACITIES)
        return cls(
            torch.zeros((patches, 1200), dtype=torch.float32, device=device),
            torch.zeros((patches + 1, 2), dtype=torch.int64, device=device),
            torch.zeros((patches, 4), dtype=torch.int64, device=device),
            torch.zeros((patches, 4), dtype=torch.float32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@weight_container((
    "qkv_weight",
    "qkv_bias",
    "out_weight",
    "out_bias",
    "ln_before_weight",
    "ln_before_bias",
    "ln_after_weight",
    "ln_after_bias",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
    "lambda_1",
    "lambda_2",
))
@dataclass(frozen=True)
class Sm103VisionLayerWeights:
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    out_weight: torch.Tensor
    out_bias: torch.Tensor
    ln_before_weight: torch.Tensor
    ln_before_bias: torch.Tensor
    ln_after_weight: torch.Tensor
    ln_after_bias: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor
    lambda_1: torch.Tensor
    lambda_2: torch.Tensor


@weight_container((
    "class_embedding",
    "cls_position_embedding",
    "patch_weight",
    "position_embedding",
    "pre_ln_weight",
    "pre_ln_bias",
    "layers",
    "merger_w1",
    "merger_b1",
    "merger_w2",
    "merger_b2",
))
@dataclass(frozen=True)
class Sm103VisionWeights:
    class_embedding: torch.Tensor
    cls_position_embedding: torch.Tensor
    patch_weight: torch.Tensor
    position_embedding: torch.Tensor
    pre_ln_weight: torch.Tensor
    pre_ln_bias: torch.Tensor
    layers: tuple[Sm103VisionLayerWeights, ...]
    merger_w1: torch.Tensor
    merger_b1: torch.Tensor | None
    merger_w2: torch.Tensor
    merger_b2: torch.Tensor | None
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @classmethod
    def load(
        cls,
        reader,
        *,
        text_hidden: int,
        device: torch.device,
        num_layers: int = 23,
        layer_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ) -> Sm103VisionWeights:
        prefix = "model.vision_tower."

        def dev_bf16(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            src = reader.tensor(prefix + name)
            if src.dtype != torch.bfloat16 or tuple(src.shape) != expected_shape:
                raise ValueError(
                    f"Inkling2 vision tensor {name} expected BF16 {expected_shape}, "
                    f"got {src.dtype} {tuple(src.shape)}"
                )
            out = persistent_copy(src.to(device=device, non_blocking=True).contiguous())
            record_numeric_tensor(out)
            return out

        def opt_bf16(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor | None:
            if not reader.has(prefix + name):
                return None
            return dev_bf16(name, expected_shape)

        class_emb = dev_bf16("embeddings.class_embedding", (1024,))
        cls_pos_emb = dev_bf16("embeddings.cls_position_embedding", (1024,))
        patch_w = dev_bf16("embeddings.patch_embedding.weight", (1024, 1200))
        pos_emb = dev_bf16("embeddings.position_embedding", (1024, 1024))
        pre_ln_w = dev_bf16("pre_layernorm.weight", (1024,))
        pre_ln_b = dev_bf16("pre_layernorm.bias", (1024,))

        layers: list[Sm103VisionLayerWeights] = []
        for idx in range(num_layers):
            lp = f"layers.{idx}."
            ap = lp + "self_attn."
            qkv_w_parts = [reader.tensor(prefix + ap + f"{r}_proj.weight") for r in ("q", "k", "v")]
            qkv_b_parts = [reader.tensor(prefix + ap + f"{r}_proj.bias") for r in ("q", "k", "v")]
            if any(t.dtype != torch.bfloat16 or tuple(t.shape) != (1024, 1024) for t in qkv_w_parts):
                raise ValueError(f"Inkling2 vision {ap} Q/K/V weights must be BF16 (1024, 1024)")
            if any(t.dtype != torch.bfloat16 or tuple(t.shape) != (1024,) for t in qkv_b_parts):
                raise ValueError(f"Inkling2 vision {ap} Q/K/V biases must be BF16 (1024,)")
            qkv_w = persistent_copy(torch.cat(qkv_w_parts, dim=0).to(device=device, non_blocking=True).contiguous())
            qkv_b = persistent_copy(torch.cat(qkv_b_parts, dim=0).to(device=device, non_blocking=True).contiguous())
            record_numeric_tensor(qkv_w)
            record_numeric_tensor(qkv_b)
            del qkv_w_parts, qkv_b_parts

            layers.append(
                Sm103VisionLayerWeights(
                    qkv_weight=qkv_w,
                    qkv_bias=qkv_b,
                    out_weight=dev_bf16(ap + "out_proj.weight", (1024, 1024)),
                    out_bias=dev_bf16(ap + "out_proj.bias", (1024,)),
                    ln_before_weight=dev_bf16(lp + "layernorm_before.weight", (1024,)),
                    ln_before_bias=dev_bf16(lp + "layernorm_before.bias", (1024,)),
                    ln_after_weight=dev_bf16(lp + "layernorm_after.weight", (1024,)),
                    ln_after_bias=dev_bf16(lp + "layernorm_after.bias", (1024,)),
                    fc1_weight=dev_bf16(lp + "mlp.fc1.weight", (4096, 1024)),
                    fc1_bias=dev_bf16(lp + "mlp.fc1.bias", (4096,)),
                    fc2_weight=dev_bf16(lp + "mlp.fc2.weight", (1024, 4096)),
                    fc2_bias=dev_bf16(lp + "mlp.fc2.bias", (1024,)),
                    lambda_1=dev_bf16(lp + "lambda_1", (1024,)),
                    lambda_2=dev_bf16(lp + "lambda_2", (1024,)),
                )
            )

        merger_w1 = dev_bf16("merger.linear_1.weight", (4096, 4096))
        merger_b1 = opt_bf16("merger.linear_1.bias", (4096,))
        merger_w2 = dev_bf16("merger.linear_2.weight", (text_hidden, 4096))
        merger_b2 = opt_bf16("merger.linear_2.bias", (text_hidden,))
        return cls(
            class_embedding=class_emb,
            cls_position_embedding=cls_pos_emb,
            patch_weight=patch_w,
            position_embedding=pos_emb,
            pre_ln_weight=pre_ln_w,
            pre_ln_bias=pre_ln_b,
            layers=tuple(layers),
            merger_w1=merger_w1,
            merger_b1=merger_b1,
            merger_w2=merger_w2,
            merger_b2=merger_b2,
            layer_norm_eps=float(layer_norm_eps),
            rope_theta=float(rope_theta),
        )


@triton.jit
def _vision_rope_qk_inplace_kernel(
    QKV,
    PosIds,
    InvFreq,
    qkv_stride_r,
    qkv_stride_role,
    qkv_stride_h,
    pos_stride_r,
    H: tl.constexpr,
    PAIRS: tl.constexpr,
):
    """Apply axial 2D interleaved RoPE to Q and K in-place across all 16 vision heads."""
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, H)[:, None]
    pairs = tl.arange(0, PAIRS)[None, :]
    half: tl.constexpr = PAIRS // 2

    pos_h = tl.load(PosIds + row * pos_stride_r + 0).to(tl.float32)
    pos_w = tl.load(PosIds + row * pos_stride_r + 1).to(tl.float32)
    freq = tl.load(InvFreq + (pairs % half)).to(tl.float32)
    coord = tl.where(pairs < half, pos_w, pos_h)
    angle = coord * freq
    cos = tl.cos(angle)
    sin = tl.sin(angle)

    row_base = QKV + row * qkv_stride_r + heads * qkv_stride_h
    for role in tl.static_range(2):
        base = row_base + role * qkv_stride_role
        even = tl.load(base + 2 * pairs).to(tl.float32)
        odd = tl.load(base + 2 * pairs + 1).to(tl.float32)
        tl.store(base + 2 * pairs, (even * cos - odd * sin).to(tl.bfloat16))
        tl.store(base + 2 * pairs + 1, (odd * cos + even * sin).to(tl.bfloat16))


def _bf16_linear_bias(
    source: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty((source.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=source.device)
    if bias is None:
        torch.mm(source, weight.T, out=out)
    else:
        torch.addmm(bias, source, weight.T, out=out)
    return out


def _sm103_vision_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    rows = q.shape[0]
    if q.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        from flash_attn.cute.interface import _flash_attn_fwd

        # Zero tail rows [cu_seqlens[1]:rows] so graph_pool NaNs never enter Layer l+1 K/V TMA tiles.
        out.zero_()
        _flash_attn_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=rows,
            max_seqlen_k=rows,
            softmax_scale=0.125,
            causal=False,
            pack_gqa=False,
            num_splits=1,
            disable_scheduler_metadata=True,
            return_lse=False,
            out=out,
        )
        return out

    out.zero_()
    for b in range(cu_seqlens.numel() - 1):
        s = int(cu_seqlens[b].item())
        e = int(cu_seqlens[b + 1].item())
        if e > s:
            qb = q[s:e].transpose(0, 1).unsqueeze(0).float()
            kb = k[s:e].transpose(0, 1).unsqueeze(0).float()
            vb = v[s:e].transpose(0, 1).unsqueeze(0).float()
            att = F.scaled_dot_product_attention(qb, kb, vb, scale=0.125, is_causal=False)
            out[s:e].copy_(att.squeeze(0).transpose(0, 1).to(out.dtype))
    return out


class PreparedSm103Vision:
    """SM103 23-layer BF16 vision encoder using tml-fa4 varlen attention and cuBLASLt GEMMs."""

    def __init__(self, capacity: int, weights: Sm103VisionWeights, *, device: torch.device):
        if capacity <= 0 or capacity % 4:
            raise ValueError("Inkling2 vision patch capacity must be positive and divisible by four")
        self.capacity = int(capacity)
        self.weights = weights
        spatial_dim = 64 // 2
        inv_freq = 1.0 / (
            weights.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.inv_freq = (
            persistent_copy(inv_freq.to(device=device))
            if device.type == "cuda"
            else inv_freq.to(device=device)
        )

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        w = self.weights
        rows = self.capacity + 1
        patches = _bf16_linear_bias(pixels, w.patch_weight)
        positions = (
            F.embedding(metadata.interpolation_indices, w.position_embedding).float()
            * metadata.interpolation_weights[:, :, None]
        ).sum(1)
        patches.add_(positions.to(patches.dtype))
        del positions

        cls = (w.class_embedding + w.cls_position_embedding).to(patches.dtype)
        hidden = F.layer_norm(
            torch.cat((cls[None], patches), dim=0),
            (1024,),
            w.pre_ln_weight,
            w.pre_ln_bias,
            w.layer_norm_eps,
        )
        del patches

        qkv = torch.empty((rows, 3072), dtype=torch.bfloat16, device=pixels.device)
        attn_out = torch.empty((rows, 16, 64), dtype=torch.bfloat16, device=pixels.device)
        projected = torch.empty((rows, 1024), dtype=torch.bfloat16, device=pixels.device)
        intermediate = torch.empty((rows, 4096), dtype=torch.bfloat16, device=pixels.device)

        for layer in w.layers:
            normed = F.layer_norm(hidden, (1024,), layer.ln_before_weight, layer.ln_before_bias, w.layer_norm_eps)
            _bf16_linear_bias(normed, layer.qkv_weight, layer.qkv_bias, out=qkv)
            del normed
            qkv_4d = qkv.view(rows, 3, 16, 64)
            _vision_rope_qk_inplace_kernel[(rows,)](
                qkv_4d,
                metadata.position_ids,
                self.inv_freq,
                qkv_4d.stride(0),
                qkv_4d.stride(1),
                qkv_4d.stride(2),
                metadata.position_ids.stride(0),
                H=16,
                PAIRS=32,
                num_warps=4,
                enable_fp_fusion=False,
            )
            query, key, value = qkv_4d.unbind(1)
            _sm103_vision_varlen_attention(query, key, value, metadata.cu_seqlens, attn_out)
            _bf16_linear_bias(attn_out.view(rows, 1024), layer.out_weight, layer.out_bias, out=projected)
            hidden = hidden + layer.lambda_1 * projected

            normed2 = F.layer_norm(hidden, (1024,), layer.ln_after_weight, layer.ln_after_bias, w.layer_norm_eps)
            _bf16_linear_bias(normed2, layer.fc1_weight, layer.fc1_bias, out=intermediate)
            del normed2
            torch.ops.aten.gelu.out(intermediate, approximate="none", out=intermediate)
            _bf16_linear_bias(intermediate, layer.fc2_weight, layer.fc2_bias, out=projected)
            hidden = hidden + layer.lambda_2 * projected

        del qkv, attn_out, projected, intermediate
        merged_in = hidden[1:].reshape(self.capacity // 4, 4096)
        merged = _bf16_linear_bias(merged_in, w.merger_w1, w.merger_b1)
        torch.ops.aten.gelu.out(merged, approximate="none", out=merged)
        output = _bf16_linear_bias(merged, w.merger_w2, w.merger_b2)
        live = torch.arange(self.capacity // 4, device=pixels.device) < metadata.num_features
        return output.masked_fill_(~live[:, None], 0)


class PreparedSm103VisionGeneration:
    """Validate uploaded image patches, run PreparedSm103Vision, and publish merged features."""

    def __init__(
        self,
        encoder: PreparedSm103Vision,
        inputs: VisionInputs,
        state,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self):
        return self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features, offset = i.vision_num_patches, i.vision_num_features, i.vision_feature_offset
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0) & (features == count // 4)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count + 1)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        patch_live = torch.arange(capacity, device=count.device) < count
        row_live = torch.arange(capacity + 1, device=count.device) < count + 1
        pixels, positions = i.vision_pixel_values[:capacity], i.vision_position_ids[: capacity + 1]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        valid &= (~patch_live[:, None] | torch.isfinite(pixels)).all()
        valid &= (positions[0] == 0).all()
        valid &= (~row_live[1:, None] | ((positions[1:] > 0) & (positions[1:] <= count))).all()
        valid &= (~patch_live[:, None] | ((indices >= 0) & (indices < 1024))).all()
        valid &= (~patch_live[:, None] | (torch.isfinite(weights) & (weights >= 0) & (weights <= 1))).all()
        valid &= (~patch_live | ((weights.sum(-1) - 1).abs() <= 1e-6)).all()
        errors = (~valid).to(torch.int32)
        m = VisionMetadata(
            torch.where(valid & row_live[:, None], positions, 0),
            torch.where(valid & patch_live[:, None], indices, 0),
            torch.where(valid & patch_live[:, None], weights, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
            torch.where(valid, features, 0),
        )
        source = pixels.to(torch.bfloat16)
        source.masked_fill_(~(valid & patch_live[:, None]), 0)
        output = e(source, m)
        feature_live = torch.arange(capacity // 4, device=count.device) < features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, m.num_features, errors)
        return output, errors

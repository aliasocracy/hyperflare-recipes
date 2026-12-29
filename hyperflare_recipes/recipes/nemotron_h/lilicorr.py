# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate-lattice correlations and predecessor-conditioned draft logits."""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy


def _projection(source, weights, output, *, session, name, workspace):
    weight, bias = weights
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)
    return QuantizedProjection(source, weight, output, session=session, name=name,
        workspace=workspace, activation_mode="auto", bias=bias)


def _output_width(weight):
    return weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features


@triton.jit
def _lattice_features_ln_kernel(
    LogP, Weight, Bias, Out,
    B: tl.constexpr, S: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
):
    """Build 5 BF16 candidate features from log-probs and apply LayerNorm(5, eps=1e-5)."""
    bs = tl.program_id(0).to(tl.int64)
    ks = tl.arange(0, K_PAD)
    km = ks < K
    lp = tl.load(LogP + bs * K + ks, mask=km, other=-float("inf")).to(tl.float32)
    row_max = tl.max(lp, axis=0)
    f0 = lp.to(tl.bfloat16).to(tl.float32)
    f1 = tl.exp(lp).to(tl.bfloat16).to(tl.float32)
    f2 = (lp - row_max).to(tl.bfloat16).to(tl.float32)
    f3 = (ks.to(tl.float32) / float(K - 1)).to(tl.bfloat16).to(tl.float32)
    f4 = (ks == 0).to(tl.float32).to(tl.bfloat16).to(tl.float32)

    mean = (f0 + f1 + f2 + f3 + f4) * 0.2
    d0, d1, d2, d3, d4 = f0 - mean, f1 - mean, f2 - mean, f3 - mean, f4 - mean
    var = (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4) * 0.2
    inv = tl.rsqrt(var + 1e-5)

    w0 = tl.load(Weight + 0).to(tl.float32)
    w1 = tl.load(Weight + 1).to(tl.float32)
    w2 = tl.load(Weight + 2).to(tl.float32)
    w3 = tl.load(Weight + 3).to(tl.float32)
    w4 = tl.load(Weight + 4).to(tl.float32)
    b0 = tl.load(Bias + 0).to(tl.float32)
    b1 = tl.load(Bias + 1).to(tl.float32)
    b2 = tl.load(Bias + 2).to(tl.float32)
    b3 = tl.load(Bias + 3).to(tl.float32)
    b4 = tl.load(Bias + 4).to(tl.float32)

    base = (bs * K + ks.to(tl.int64)) * 5
    tl.store(Out + base + 0, (d0 * inv * w0 + b0).to(tl.bfloat16), mask=km)
    tl.store(Out + base + 1, (d1 * inv * w1 + b1).to(tl.bfloat16), mask=km)
    tl.store(Out + base + 2, (d2 * inv * w2 + b2).to(tl.bfloat16), mask=km)
    tl.store(Out + base + 3, (d3 * inv * w3 + b3).to(tl.bfloat16), mask=km)
    tl.store(Out + base + 4, (d4 * inv * w4 + b4).to(tl.bfloat16), mask=km)


@triton.jit
def _lattice_combine_states_kernel(
    Token, Passed, Feat, SlotEmb, RankEmb, Out,
    S: tl.constexpr, K: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fuse token + passed + feat_down + slot_emb + rank_emb into [B*S*K, H]."""
    row = tl.program_id(0).to(tl.int64)
    bs = row // K
    k = row - bs * K
    s = bs % S
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    acc = tl.load(Token + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    acc = (acc + tl.load(Passed + bs * H + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    acc = (acc + tl.load(Feat + row * H + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    acc = (acc + tl.load(SlotEmb + s * H + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    acc = (acc + tl.load(RankEmb + k * H + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + row * H + cols, acc, mask=mask)


def _lattice_attention_launch_config(seq_pad: int, head_dim: int) -> tuple[int, int]:
    """Return ``(block_q, num_warps)`` for ``_lattice_attention_kernel``.

    At ``SEQ_PAD >= 128`` and ``HEAD_DIM >= 128`` (for example, 15 draft slots
    x 8 candidates = 120 tokens at ``block_size=16``, ``HEAD_DIM=128``),
    materializing full ``[128, 128]`` Q, K, V, and FP32 score tiles in a 4-warp
    CTA overflows the 255-register limit and spills to local memory. Tiling Q
    into 32-row blocks with 8 warps keeps registers spill-free and expands CTA
    parallelism across SMs, while smaller ``(seq_pad, head_dim)`` shapes remain
    on the untiled 4-warp path.
    """
    if seq_pad >= 128 and head_dim >= 128:
        return 32, 8
    return seq_pad, 4


@triton.jit
def _lattice_attention_kernel(
    QKV, Bias, Out,
    qkv_row_stride, bias_h_stride, out_row_stride,
    SEQ: tl.constexpr, SEQ_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Fused full self-attention with relative-slot bias directly over packed [B*SEQ, 3*H*D] QKV."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kv_offs = tl.arange(0, SEQ_PAD)
    d_offs = tl.arange(0, HEAD_DIM)
    kv_valid = kv_offs < SEQ
    if BLOCK_Q == SEQ_PAD:
        q_offs = kv_offs
        q_valid = kv_valid
    else:
        q_offs = tl.program_id(2) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        q_valid = q_offs < SEQ

    q_row_ptrs = (b * SEQ + q_offs[:, None].to(tl.int64)) * qkv_row_stride
    kv_row_ptrs = (b * SEQ + kv_offs[:, None].to(tl.int64)) * qkv_row_stride
    q_col = h * HEAD_DIM + d_offs[None, :]
    k_col = (HEADS + h) * HEAD_DIM + d_offs[None, :]
    v_col = (2 * HEADS + h) * HEAD_DIM + d_offs[None, :]
    q = tl.load(QKV + q_row_ptrs + q_col, mask=q_valid[:, None], other=0.0)
    k = tl.load(QKV + kv_row_ptrs + k_col, mask=kv_valid[:, None], other=0.0)
    v = tl.load(QKV + kv_row_ptrs + v_col, mask=kv_valid[:, None], other=0.0)

    bias_ptrs = Bias + h * bias_h_stride + q_offs[:, None].to(tl.int64) * SEQ + kv_offs[None, :].to(tl.int64)
    bias_mask = q_valid[:, None] & kv_valid[None, :]
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0).to(tl.float32)

    scores = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE + bias
    scores = tl.where(kv_valid[None, :], scores, -float("inf"))
    row_max = tl.max(scores, axis=1)
    weights = tl.exp(scores - row_max[:, None])
    probs = (weights / tl.sum(weights, axis=1)[:, None]).to(tl.bfloat16)
    attended = tl.dot(probs, v).to(tl.bfloat16)
    out_ptrs = Out + (b * SEQ + q_offs[:, None].to(tl.int64)) * out_row_stride + q_col
    tl.store(out_ptrs, attended, mask=q_valid[:, None])


@triton.jit
def _lattice_build_self_cross_kernel(
    States, Anchor, Out,
    SK: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pack [states, states * anchor] into [B*S*K, 2*H] in one pass."""
    row = tl.program_id(0).to(tl.int64)
    b = row // SK
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(States + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(Anchor + b * H + cols, mask=mask, other=0.0).to(tl.float32)
    base = Out + row * (2 * H) + cols
    tl.store(base, x.to(tl.bfloat16), mask=mask)
    tl.store(base + H, (x * a).to(tl.bfloat16), mask=mask)


@triton.jit
def _lattice_silu_add_anchor_kernel(
    SelfCross, AnchorFactor, Out,
    SK: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fuse factor_self_cross + factor_anchor broadcast + SiLU."""
    row = tl.program_id(0).to(tl.int64)
    b = row // SK
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    sc = tl.load(SelfCross + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    af = tl.load(AnchorFactor + b * H + cols, mask=mask, other=0.0).to(tl.float32)
    pre = (sc + af).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * H + cols, (pre * tl.sigmoid(pre)).to(tl.bfloat16), mask=mask)


@triton.jit
def _lattice_edge_scores_kernel(
    Edges, AnchorOut, Out,
    S: tl.constexpr, K: tl.constexpr, K_PAD: tl.constexpr,
    F_DIM: tl.constexpr, BLOCK_F: tl.constexpr,
    VEC_EPS: tl.constexpr, LOGIT_SCALE: tl.constexpr,
):
    """Fuse L2-normalization of edges & anchor_out with first/adjacent-slot dot products."""
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    ks = tl.arange(0, K_PAD)
    km = ks < K
    f_offs = tl.arange(0, BLOCK_F)

    in_sq = tl.zeros((K_PAD,), dtype=tl.float32)
    if s == 0:
        anc_sq = tl.full((), 0.0, dtype=tl.float32)
        dot_first = tl.zeros((K_PAD,), dtype=tl.float32)
        in_base = Edges + ((b * S) * K + ks[:, None].to(tl.int64)) * (2 * F_DIM) + F_DIM
        anc_base = AnchorOut + b * F_DIM
        for f0 in tl.static_range(0, F_DIM, BLOCK_F):
            fc = f0 + f_offs
            fm = fc < F_DIM
            iv = tl.load(in_base + fc[None, :], mask=km[:, None] & fm[None, :], other=0.0).to(tl.float32)
            av = tl.load(anc_base + fc, mask=fm, other=0.0).to(tl.float32)
            in_sq += tl.sum(iv * iv, axis=1)
            anc_sq += tl.sum(av * av, axis=0)
            dot_first += tl.sum(iv * av[None, :], axis=1)
        in_inv = 1.0 / tl.maximum(tl.sqrt(in_sq), VEC_EPS)
        anc_inv = 1.0 / tl.maximum(tl.sqrt(anc_sq), VEC_EPS)
        scores_1d = dot_first * (anc_inv * in_inv) * LOGIT_SCALE
        dst0 = Out + (b * S) * (K * K) + ks[:, None].to(tl.int64) * K + ks[None, :].to(tl.int64)
        tl.store(dst0, tl.broadcast_to(scores_1d[None, :], (K_PAD, K_PAD)), mask=km[:, None] & km[None, :])
    else:
        out_sq = tl.zeros((K_PAD,), dtype=tl.float32)
        dots = tl.zeros((K_PAD, K_PAD), dtype=tl.float32)
        out_base = Edges + ((b * S + (s - 1)) * K + ks[:, None].to(tl.int64)) * (2 * F_DIM)
        in_base = Edges + ((b * S + s) * K + ks[:, None].to(tl.int64)) * (2 * F_DIM) + F_DIM
        for f0 in tl.static_range(0, F_DIM, BLOCK_F):
            fc = f0 + f_offs
            fm = fc < F_DIM
            ov = tl.load(out_base + fc[None, :], mask=km[:, None] & fm[None, :], other=0.0).to(tl.float32)
            iv = tl.load(in_base + fc[None, :], mask=km[:, None] & fm[None, :], other=0.0).to(tl.float32)
            out_sq += tl.sum(ov * ov, axis=1)
            in_sq += tl.sum(iv * iv, axis=1)
            dots += tl.dot(ov, tl.trans(iv), input_precision="ieee")
        out_inv = 1.0 / tl.maximum(tl.sqrt(out_sq), VEC_EPS)
        in_inv = 1.0 / tl.maximum(tl.sqrt(in_sq), VEC_EPS)
        scores_2d = dots * (out_inv[:, None] * in_inv[None, :]) * LOGIT_SCALE
        dst = Out + (b * S + s) * (K * K) + ks[:, None].to(tl.int64) * K + ks[None, :].to(tl.int64)
        tl.store(dst, scores_2d, mask=km[:, None] & km[None, :])


class _LatticeLayer:
    def __init__(self, weights, source, *, batch, heads, eps, session, name, workspace,
                 has_previous=False, examples=None):
        self.weights, self.batch, self.heads, self.eps = weights, batch, heads, eps
        rows, hidden = source.shape
        self.seq_len = rows // batch
        self.head_dim = hidden // heads
        self.use_fused_attn = (
            self.seq_len <= 128
            and 16 <= self.head_dim <= 128
            and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self.normalized = declaration_tensor(examples, "nemotron.lattice.layer.normalized", source.shape, torch.bfloat16, source.device)
        self.projected = declaration_tensor(examples, "nemotron.lattice.layer.qkv", (rows, 3 * hidden), torch.bfloat16, source.device)
        self.attended = declaration_tensor(examples, "nemotron.lattice.layer.attended", source.shape, torch.bfloat16, source.device)
        self.attn_norm = PreparedRMSNorm(source, weights["attn_norm"], self.normalized,
            eps=eps, residual=self.normalized if has_previous else None,
            session=session, name=name + ".attn_norm")
        self.qkv = _projection(self.normalized, weights["qkv"], self.projected,
            session=session, name=name + ".qkv", workspace=workspace)
        self.output = _projection(self.attended, weights["output"],
            declaration_tensor(examples, "nemotron.lattice.layer.output", source.shape, torch.bfloat16, source.device),
            session=session, name=name + ".output", workspace=workspace)
        self.mlp_norm = PreparedRMSNorm(source, weights["mlp_norm"], self.normalized,
            eps=eps, residual=self.normalized, session=session, name=name + ".mlp_norm")
        up, down = weights["mlp"]
        self.mlp_up = _projection(self.normalized, (up[0], up[1]),
            declaration_tensor(examples, "nemotron.lattice.layer.mlp_up", (rows, _output_width(up[0])), torch.bfloat16, source.device),
            session=session, name=name + ".mlp.up", workspace=workspace)
        self.mlp_down = _projection(declaration_tensor(examples, "nemotron.lattice.layer.mlp_intermediate",
            (rows, _output_width(up[0])), torch.bfloat16, source.device), (down[0], down[1]),
            declaration_tensor(examples, "nemotron.lattice.layer.mlp_down", source.shape, torch.bfloat16, source.device),
            session=session, name=name + ".mlp.down", workspace=workspace)

    def functional(self, *, session):
        self.attn_norm = self.attn_norm.functional()
        self.mlp_norm = self.mlp_norm.functional()
        for operation in (self.qkv, self.output, self.mlp_up, self.mlp_down):
            operation.functional(session=session)
        self.normalized = self.projected = self.attended = None
        return self

    def __call__(self, residual, previous, bias):
        b, h, hidden = self.batch, self.heads, residual.shape[-1]
        normalized = self.attn_norm(residual, previous)
        qkv = self.qkv(normalized)
        if self.use_fused_attn and qkv.dtype == torch.bfloat16 and qkv.is_contiguous():
            attended = torch.empty_like(residual)
            seq_pad = max(16, triton.next_power_of_2(self.seq_len))
            block_q, num_warps = _lattice_attention_launch_config(seq_pad, self.head_dim)
            q_tiles = triton.cdiv(self.seq_len, block_q)
            torch.library.wrap_triton(_lattice_attention_kernel)[(b, h, q_tiles)](
                qkv, bias, attended,
                qkv.stride(0), bias.stride(1), attended.stride(0),
                SEQ=self.seq_len, SEQ_PAD=seq_pad,
                BLOCK_Q=block_q,
                HEADS=h, HEAD_DIM=self.head_dim,
                SCALE=1.0 / math.sqrt(self.head_dim),
                num_warps=num_warps, enable_fp_fusion=False,
            )
        else:
            qkv_view = qkv.view(b, -1, 3, h, hidden // h)
            q, k, v = (qkv_view[:, :, i].transpose(1, 2) for i in range(3))
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape_as(residual)
        attn_out = self.output(attended)
        normalized = self.mlp_norm(residual, attn_out)
        return self.mlp_down(F.silu(self.mlp_up(normalized)))


class PreparedLattice:
    """Compute learned first-slot and adjacent-slot scores from raw head log probabilities."""

    def __init__(self, weights, config, token_embeddings, log_probabilities, pass_hidden, anchor_hidden, *,
                 session, name, workspace, examples=None):
        c = config.text["dflash_config"]
        self.weights, self.eps = weights, config.text["rms_norm_eps"]
        self.vector_eps, self.logit_scale = c["lilicorr_vector_eps"], c["lilicorr_logit_scale"]
        b, slots, k = log_probabilities.shape
        hidden = c["lilicorr_hidden_size"]
        if not 1 <= slots < config.block_size or k != c["lilicorr_candidate_topk"]:
            raise ValueError("LiLiCorr lattice dimensions exceed the trained block or candidate count")
        self.batch, self.slots, self.top_k, self.hidden = b, slots, k, hidden
        self.factor_dim = c["lilicorr_factor_dim"]
        rows = b * slots * k
        def matrix(role, n, width):
            return declaration_tensor(examples, "nemotron.lattice." + role,
                                      (n, width), torch.bfloat16, log_probabilities.device)
        self.states, self.features, self.anchor = matrix("states", rows, hidden), matrix("features", rows, 5), matrix("anchor", b, hidden)
        self.token = _projection(token_embeddings.view(rows, -1), weights["token_proj"], matrix("token", rows, hidden),
            session=session, name=name + ".token", workspace=workspace)
        self.passed = _projection(pass_hidden.reshape(b * slots, -1), weights["pass_hidden_proj"], matrix("passed", b * slots, hidden),
            session=session, name=name + ".pass_hidden", workspace=workspace)
        self.context = _projection(anchor_hidden, weights["context_proj"], matrix("context", b, hidden),
            session=session, name=name + ".context", workspace=workspace)
        up, down = weights["feature_mlp"]
        self.feature_up = _projection(self.features, (up[0], up[1]), matrix("feature_up", rows, hidden),
            session=session, name=name + ".features.up", workspace=workspace)
        self.feature_down = _projection(matrix("feature_intermediate", rows, _output_width(up[0])),
            (down[0], down[1]), matrix("feature_down", rows, hidden),
            session=session, name=name + ".features.down", workspace=workspace)
        self.layers = tuple(_LatticeLayer(w, self.states, batch=b, heads=c["lilicorr_num_heads"], eps=self.eps,
            session=session, name=f"{name}.layer{i}", workspace=workspace,
            has_previous=(i > 0), examples=examples)
            for i, w in enumerate(weights["layers"]))
        self.output_norm = PreparedRMSNorm(self.states, weights["output_norm"],
            matrix("output_norm", rows, hidden), eps=self.eps,
            residual=self.states if self.layers else None,
            session=session, name=name + ".output_norm")
        self.anchor_norm = PreparedRMSNorm(self.anchor, weights["anchor_norm"],
            matrix("anchor_norm", b, hidden), eps=self.eps,
            session=session, name=name + ".anchor_norm")
        factors, bias = weights["factor"]
        if len(factors) == 2:
            self.fused_factor = True
            self.self_cross_input = matrix("self_cross_input", rows, 2 * hidden)
            self.factor_self_cross = _projection(self.self_cross_input, (factors[0], bias),
                matrix("factor_self_cross", rows, hidden),
                session=session, name=name + ".factor_self_cross", workspace=workspace)
            self.factor_anchor = _projection(self.anchor, (factors[1], None),
                matrix("factor_anchor", b, hidden),
                session=session, name=name + ".factor_anchor", workspace=workspace)
            self.factor_self = self.factor_cross = self.cross_input = None
        else:
            self.fused_factor = False
            self.self_cross_input = self.factor_self_cross = None
            self.cross_input = matrix("cross_input", rows, hidden)
            self.factor_self = _projection(self.states, (factors[0], bias), matrix("factor_self", rows, hidden),
                session=session, name=name + ".factor_self", workspace=workspace)
            self.factor_anchor = _projection(self.anchor, (factors[1], None), matrix("factor_anchor", b, hidden),
                session=session, name=name + ".factor_anchor", workspace=workspace)
            self.factor_cross = _projection(self.cross_input, (factors[2], None), matrix("factor_cross", rows, hidden),
                session=session, name=name + ".factor_cross", workspace=workspace)
        self.factor_hidden = matrix("factor_hidden", rows, hidden)
        self.edges = _projection(self.factor_hidden, weights["edges"], matrix("edges", rows, 2 * self.factor_dim),
            session=session, name=name + ".edges", workspace=workspace)
        self.anchor_out = _projection(self.anchor, weights["anchor_out_head"], matrix("anchor_out", b, self.factor_dim),
            session=session, name=name + ".anchor_out", workspace=workspace)
        self.device, self.block_size = log_probabilities.device, config.block_size
        self.slot_emb = persistent_copy(weights["slot_embedding"][0, 0, :slots].contiguous())
        self.rank_emb = persistent_copy(weights["rank_embedding"][0, 0, :k].contiguous())
        slot_ids = torch.arange(slots, device=self.device).repeat_interleave(k)
        relative = slot_ids[:, None] - slot_ids[None, :]
        relative_bias = weights["relative_slot_bias"][:, relative + config.block_size - 1]
        attention_bias = (
            relative_bias
            + (relative == 0).to(relative_bias.dtype)[None] * weights["same_slot_bias"][:, None, None]
        )[None].contiguous()
        self.attention_bias = persistent_copy(attention_bias)

    def functional(self, *, session):
        self.output_norm = self.output_norm.functional()
        self.anchor_norm = self.anchor_norm.functional()
        ops = [self.token, self.passed, self.context, self.feature_up, self.feature_down,
               self.factor_anchor, self.edges, self.anchor_out]
        if self.fused_factor:
            ops.append(self.factor_self_cross)
        else:
            ops.extend((self.factor_self, self.factor_cross))
        for operation in ops:
            operation.functional(session=session)
        for layer in self.layers:
            layer.functional(session=session)
        self.states = self.features = self.anchor = self.cross_input = self.self_cross_input = self.factor_hidden = None
        return self

    def __call__(self, token_embeddings, log_probabilities, pass_hidden, anchor_hidden, anchor_valid):
        b, s, k, h = self.batch, self.slots, self.top_k, self.hidden
        rows = b * s * k
        features = torch.empty((rows, 5), dtype=torch.bfloat16, device=log_probabilities.device)
        weight, bias = self.weights["feature_norm"]
        torch.library.wrap_triton(_lattice_features_ln_kernel)[(b * s,)](
            log_probabilities.contiguous(), weight, bias, features,
            B=b, S=s, K=k, K_PAD=max(2, triton.next_power_of_2(k)),
            num_warps=1, enable_fp_fusion=False,
        )
        token = self.token(token_embeddings.view(rows, -1))
        passed = self.passed(pass_hidden.reshape(b * s, -1))
        feat = self.feature_down(F.silu(self.feature_up(features)))
        residual = torch.empty((rows, h), dtype=torch.bfloat16, device=log_probabilities.device)
        torch.library.wrap_triton(_lattice_combine_states_kernel)[(rows,)](
            token, passed, feat, self.slot_emb, self.rank_emb, residual,
            S=s, K=k, H=h, BLOCK=triton.next_power_of_2(h),
            num_warps=4, enable_fp_fusion=False,
        )
        previous = None
        for layer in self.layers:
            previous = layer(residual, previous, self.attention_bias)
        states = self.output_norm(residual, previous)
        anchor_raw = self.context(anchor_hidden) * anchor_valid[:, None].to(anchor_hidden.dtype)
        anchor = self.anchor_norm(anchor_raw)
        if self.fused_factor:
            self_cross_in = torch.empty((rows, 2 * h), dtype=torch.bfloat16, device=states.device)
            torch.library.wrap_triton(_lattice_build_self_cross_kernel)[(rows,)](
                states, anchor, self_cross_in,
                SK=s * k, H=h, BLOCK=triton.next_power_of_2(h),
                num_warps=4, enable_fp_fusion=False,
            )
            sc = self.factor_self_cross(self_cross_in)
            af = self.factor_anchor(anchor)
            factor_act = torch.empty((rows, h), dtype=torch.bfloat16, device=states.device)
            torch.library.wrap_triton(_lattice_silu_add_anchor_kernel)[(rows,)](
                sc, af, factor_act,
                SK=s * k, H=h, BLOCK=triton.next_power_of_2(h),
                num_warps=4, enable_fp_fusion=False,
            )
        else:
            x = states.view(b, s, k, h)
            cross_input = (x * anchor[:, None, None]).flatten(0, 2)
            pre = self.factor_self(states).view(b, s, k, h) + self.factor_anchor(anchor)[:, None, None]
            pre = pre + self.factor_cross(cross_input).view(b, s, k, h)
            factor_act = F.silu(pre).flatten(0, 2)
        edges = self.edges(factor_act)
        anchor_out = self.anchor_out(anchor)
        scores = torch.empty((b, s, k, k), dtype=torch.float32, device=states.device)
        torch.library.wrap_triton(_lattice_edge_scores_kernel)[(b, s)](
            edges, anchor_out, scores,
            S=s, K=k, K_PAD=max(16, triton.next_power_of_2(k)),
            F_DIM=self.factor_dim, BLOCK_F=128,
            VEC_EPS=float(self.vector_eps), LOGIT_SCALE=float(self.logit_scale),
            num_warps=4, enable_fp_fusion=False,
        )
        return scores


class PreparedLatticeSelector:
    """Restrict each proposal to the lattice row selected by its realized predecessor."""

    pre_sliced = False

    def __init__(self, weights, config, embedding, hidden, logits, anchor, *, session, name, workspace,
                 examples=None, pre_sliced=False):
        b, positions, width = hidden.shape
        self.pre_sliced = bool(pre_sliced)
        self.top_k = config.text["dflash_config"]["lilicorr_candidate_topk"]
        self.slots = positions if self.pre_sliced else positions - 1
        self.ids = declaration_tensor(examples, "nemotron.lattice.selector.ids", (b, self.slots, self.top_k), torch.int64, hidden.device)
        self.logp = declaration_tensor(examples, "nemotron.lattice.selector.logp", self.ids.shape, torch.float32, hidden.device)
        self.pass_hidden = declaration_tensor(examples, "nemotron.lattice.selector.passed", (b, self.slots, width), torch.bfloat16, hidden.device)
        self.embedded = declaration_tensor(examples, "nemotron.lattice.selector.embedded", (b, self.slots, self.top_k, width), torch.bfloat16, hidden.device)
        self.lookup = PreparedEmbedding(embedding, self.ids.flatten(), self.embedded.view(-1, width),
            session=session, name=name + ".embedding")
        self.lattice = PreparedLattice(weights, config, self.embedded, self.logp, self.pass_hidden, anchor,
            session=session, name=name + ".lattice", workspace=workspace, examples=examples)
        self.batch, self.device = b, hidden.device
        self.batch_indices = persistent_copy(torch.arange(b, device=hidden.device))

    def functional(self, *, session):
        self.lookup.functional(session=session, dynamic_inputs=True)
        self.lattice.functional(session=session)
        self.ids = self.logp = self.pass_hidden = self.embedded = None
        return self

    def prepare(self, hidden, logits, anchor, anchor_valid):
        scores, _, _ = self.prepare_with_shortlists(hidden, logits, anchor, anchor_valid)
        return scores

    def prepare_from_shortlist(self, pass_hidden, unary, ids, logp, anchor, anchor_valid):
        embedded = self.lookup(ids.flatten()).view(self.batch, self.slots, self.top_k, -1)
        scores = self.lattice(embedded, logp, pass_hidden, anchor, anchor_valid)
        return scores, unary, ids

    def prepare_with_shortlists(self, hidden, logits, anchor, anchor_valid):
        values = (logits if self.pre_sliced else logits[:, 1:]).float()
        unary, ids = values.topk(self.top_k, dim=-1, sorted=True)
        logp = unary - values.logsumexp(-1, keepdim=True)
        pass_hidden = hidden if self.pre_sliced else hidden[:, 1:]
        return self.prepare_from_shortlist(pass_hidden, unary, ids, logp, anchor, anchor_valid)

    def prepare_shortlists(self, logits, *, features=None):
        if isinstance(features, tuple) and len(features) == 3:
            _, unary, ids = features
        else:
            src = logits if self.pre_sliced else logits[:, 1:]
            unary, ids = src.float().topk(self.top_k, dim=-1, sorted=True)
        if self.pre_sliced:
            return unary, ids
        prefix_shape = (self.batch, 1, self.top_k)
        unary = torch.cat((torch.full(prefix_shape, -torch.inf, dtype=unary.dtype, device=unary.device), unary), 1)
        ids = torch.cat((torch.zeros(prefix_shape, dtype=ids.dtype, device=ids.device), ids), 1)
        return unary, ids

    def score_shortlist(self, predecessor, position, selector_features, unary, ids):
        del unary
        scores = selector_features[0] if isinstance(selector_features, tuple) else selector_features
        step = position if self.pre_sliced else position - 1
        previous = (ids[:, position - 1] == predecessor[:, None]).int().argmax(-1) if step else torch.zeros_like(predecessor)
        batch_indices = getattr(self, "batch_indices", None)
        if batch_indices is None or batch_indices.device != scores.device:
            batch_indices = torch.arange(self.batch, device=scores.device)
        return scores[batch_indices, step, previous]

    def apply_shortlist(self, logits, predecessor, position, selector_features, unary, ids):
        selected = self.score_shortlist(predecessor, position, selector_features, unary, ids)
        return torch.full_like(logits, -torch.inf).scatter(1, ids[:, position], selected)

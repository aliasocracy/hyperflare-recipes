# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for the fused persistent selector + draft sampling walk kernel."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _set_params(state, temp=1.0, top_p=0.95, min_p=0.0, rep=1.0, pres=0.0, freq=0.0):
    state.parameters.copy_(torch.tensor([temp, top_p, min_p, rep, pres, freq], device=state.parameters.device))


def _make_state(device, vocab, batch, *, capacity=None, gen_id=7, seed_off=419):
    from ignition.components.sampling import DeviceRequestState, RUNNING

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=max(4, batch) if capacity is None else capacity)
    state.generation.fill_(gen_id)
    state.status.fill_(RUNNING)
    _set_params(state)
    state.top_k.fill_(20)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), gen_id, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = torch.arange(batch, dtype=torch.int64, device=device) + seed_off
    return state, slots, gens, live, seed, torch.zeros(batch, dtype=torch.int64, device=device)


def _make_selector(pred_w, succ_w, support):
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector

    selector = object.__new__(PreparedCandidateSelector)
    selector.functional_mode, selector.top_k = True, support
    selector.weights = {
        "predecessor": pred_w, "successor": succ_w,
        "projection": torch.empty((pred_w.shape[1], 16), dtype=torch.bfloat16, device=pred_w.device),
    }
    return selector


def _build_reference_chain(*, batch, depth, vocab, support, state, slots, gens, live, seed, base_offset):
    from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast, PreparedDraftDistribution

    device = state.histogram.device
    logits_ex = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
    drafts_ex = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    probs_ex = torch.zeros((batch, depth, vocab), dtype=torch.float32, device=device)
    valid_ex = torch.zeros((batch, depth), dtype=torch.bool, device=device)
    sampled_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
    scores_ex = torch.empty((batch, support), dtype=torch.float32, device=device)
    ids_ex = torch.empty((batch, depth, support), dtype=torch.int64, device=device)

    proposals = []
    for i in range(depth):
        p = PreparedDraftDistribution(
            logits_ex, state, slots, gens, live, drafts_ex,
            prefix_offset=i, seed=seed, offset=base_offset, sampled=sampled_ex,
        )
        p.bind_shortlist_scores(scores_ex, ids_ex[:, i])
        p.prepare()
        proposals.append(p)
    block = PreparedDraftBlockBroadcast(
        proposals, drafts_ex, probs_ex, valid_ex, sampled_ex,
        runtime=None, session=None, coordinator=None, name="ref.block",
    )
    for p in proposals:
        p.functional(dynamic_inputs=True)
    return proposals, block


def _run_reference_chain(proposals, block, selector, *, features, unary, ids, initial_pred, slots, gens, live, seed, base_offset):
    batch, depth, _ = features.shape
    device = features.device
    block_state = block.begin(device)
    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    sampled = torch.zeros((batch,), dtype=torch.int64, device=device)
    prev = initial_pred.clone()
    for i, sampler in enumerate(proposals):
        scores = selector.score_shortlist(prev, i, features, unary, ids)
        scratch = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in sampler.layout.items()}
        scratch["support_ids"], scratch["support_probabilities"] = block_state["support_ids"][i], block_state["support_probabilities"][i]
        sampler.run(
            scratch, None, shortlist_scores=scores, shortlist_ids=ids[:, i],
            candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
            slots=slots, generations=gens, live_rows=live,
        )
        drafts[:, i].copy_(sampled)
        block.retain(block_state, i, scratch, sampled)
        prev = sampled.clone()
    return block_state


def _apply_mode(mode, *, state, slots, gens, live, base_offset, features, unary, ids, initial_pred, gen, vocab, support, batch, depth):
    device = features.device
    if mode == "topk_disabled":
        state.top_k.fill_(0)
    elif mode == "topk_lt_support":
        state.top_k.fill_(max(1, support // 2))
    elif mode == "topk_eq_support":
        state.top_k.fill_(support)
    elif mode == "greedy_temp0":
        _set_params(state, 0.0, 1.0)
        state.top_k.fill_(1)
    elif mode == "temperature_scale":
        _set_params(state, 0.65, 0.9, 0.02)
    elif mode == "tiny_temperature":
        state.parameters[:, 0] = torch.finfo(torch.float32).tiny
    elif mode == "top_p_ties":
        features.zero_()
        unary.fill_(1.5)
        _set_params(state, 1.0, 0.25)
    elif mode == "min_p_renorm":
        _set_params(state, 1.0, 1.0, 0.35)
    elif mode == "penalties_and_inblock_repeat":
        _set_params(state, 0.8, 0.95, 0.01, 1.35, 0.25, 0.15)
        col = min(1, support - 1)
        ids[:, :, col], unary[:, :, col] = 1, 8.0
    elif mode == "penalty_overflow":
        state.histogram.fill_(2)
        state.parameters[:, 5] = -torch.finfo(torch.float32).max
    elif mode == "signed_zero_penalties":
        features.zero_()
        unary.zero_()
        unary[:, :, 0::2] = -0.0
        state.parameters[:, 4] = state.parameters[:, 5] = -0.0
    elif mode == "grammar_partial":
        state.grammar_enabled.fill_(1)
        state.grammar_mask.copy_(torch.randint(-2**31, 2**31 - 1, state.grammar_mask.shape, generator=gen, dtype=torch.int64, device=device).to(torch.int32))
    elif mode == "grammar_exhaustion_and_invalid_prop":
        state.grammar_enabled.fill_(1)
        state.grammar_mask.zero_()
        _set_params(state, 1.0, 0.95, 0.0, 1.2, 0.3, 0.2)
        if batch > 1:
            state.grammar_mask[1].fill_(-1)
    elif mode == "nan_invalidation_and_invalid_prop":
        _set_params(state, 1.0, 0.95, 0.0, 1.25, 0.2, 0.1)
        unary[:, 0, min(2, support - 1)] = float("nan")
        if depth > 1:
            unary[:, 1, 0] = 5.0
    elif mode == "neg_nan_and_posinf_topk1":
        state.top_k.fill_(1)
        neg_nan = torch.tensor([0xFFC00000], dtype=torch.uint32).view(torch.float32).item()
        unary[0, 0, min(1, support - 1)] = neg_nan
        if batch > 1:
            unary[1, 0, 0] = float("inf")
            if support > 1:
                unary[1, 0, 1] = neg_nan
    elif mode == "pos_inf_score_invalidation":
        unary[:, 0, min(1, support - 1)] = float("inf")
        if depth > 1:
            unary[:, 1, 0] = 4.0
    elif mode == "duplicate_shortlist_ids":
        if support >= 4:
            ids[:, :, 2], ids[:, :, 3] = ids[:, :, 0], ids[:, :, 1]
        elif support >= 2:
            ids[:, :, 1] = ids[:, :, 0]
    elif mode == "duplicate_shortlist_ids_tight_topk":
        state.top_k.fill_(min(2, support))
        if support >= 4:
            ids[:, :, 2], ids[:, :, 3] = ids[:, :, 0], ids[:, :, 1]
        elif support >= 2:
            ids[:, :, 1] = ids[:, :, 0]
    elif mode == "out_of_range_ids_and_pred":
        ids[:, :, 0] = -1
        if support > 1:
            ids[:, :, 1] = vocab + 5
        initial_pred[-1] = vocab + 2
        if batch > 1:
            initial_pred[0] = -3
    elif mode == "token_zero_kept_and_padded":
        features.zero_()
        ids[:, :, 0] = 0
        unary.fill_(-10.0)
        unary[:, :, 0] = 3.0
        if support > 1:
            unary[:, :, 1] = 2.0
        state.top_k.fill_(min(2, support))
    elif mode == "inactive_duplicate_stale_slots":
        live.fill_(max(1, batch - 1))
        if batch >= 2:
            gens[-1] = 99
        if batch >= 3:
            slots[1] = slots[0]
        if batch >= 4:
            state.status[2] = 0
    elif mode == "rng_offset_wrap":
        base_offset.fill_(2**32 - 4)


@pytest.mark.parametrize("batch,depth,vocab,support,rank_dim", [
    (1, 5, 257, 16, 16),
    (4, 7, 1024, 16, 256),  # Multi-tile R=256 (2 x BLOCK_R=128) matching Qwen3.8.
    (2, 5, 512, 16, 192),   # Multi-tile R=192 exercising second tile + r_valid tail masking.
    (4, 3, 17, 12, 12),     # Small vocab < top_k=20 and non-power-of-two support & rank_dim.
    (2, 5, 512, 20, 64),    # Non-power-of-two support > 16 (K_PAD=32).
    (2, 1, 8, 16, 16),      # vocab < support and minimum depth=1 (D_PAD=2).
    (2, 2, 32, 1, 16),      # Minimum support=1 (K_PAD=2, K_OUT=1 in compact mode).
])
@torch.no_grad()
def test_fused_walk_matches_reference_across_all_sampling_modes(batch, depth, vocab, support, rank_dim):
    """Fused walk matches multi-step score_shortlist + PreparedDraftDistribution in both scatter and compact modes."""
    from hyperflare_recipes.components.draft_sampling import (
        PreparedDraftBlockBroadcast, can_fused_selector_draft_walk, can_prepare_fused_selector_walk, fused_selector_draft_walk,
    )
    from ignition.components.sampling import RUNNING

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(8100 + batch * 17 + depth * 5 + support)

    # Dyadic BF16 codebook entries make BF16 dot products associative across reduction orders.
    pred_w = (torch.randint(-2, 3, (vocab, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    succ_w = (torch.randint(-2, 3, (vocab, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    selector = _make_selector(pred_w, succ_w, support)
    state, slots, gens, live, seed, base_offset = _make_state(device, vocab, batch)
    assert can_prepare_fused_selector_walk(selector, batch, depth, state)

    proposals, block = _build_reference_chain(
        batch=batch, depth=depth, vocab=vocab, support=support,
        state=state, slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )
    compact_block = PreparedDraftBlockBroadcast(
        (), torch.zeros((batch, depth), dtype=torch.int64, device=device), None,
        torch.zeros((batch, depth), dtype=torch.bool, device=device),
        torch.zeros((batch,), dtype=torch.int64, device=device),
        runtime=None, session=None, coordinator=None, name="compact.block",
        write_dense=False, support_width=support, compact=True,
    )

    base_features = (torch.randint(-2, 3, (batch, depth, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    base_unary = torch.randn((batch, depth, support), generator=gen, dtype=torch.float32, device=device) * 2.0
    base_ids = torch.empty((batch, depth, support), dtype=torch.int64, device=device)
    for b_idx in range(batch):
        for t in range(depth):
            if vocab >= support:
                perm = torch.randperm(vocab, generator=gen, device=device)[:support]
                perm[0] = 0
                base_ids[b_idx, t].copy_(perm)
            else:
                base_ids[b_idx, t].copy_(torch.arange(support, device=device) % vocab)
    base_pred = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64, device=device)

    modes = (
        "default_topk20", "topk_disabled", "topk_lt_support", "topk_eq_support", "greedy_temp0",
        "temperature_scale", "tiny_temperature", "top_p_ties", "min_p_renorm",
        "penalties_and_inblock_repeat", "penalty_overflow", "signed_zero_penalties",
        "grammar_partial", "grammar_exhaustion_and_invalid_prop", "nan_invalidation_and_invalid_prop",
        "neg_nan_and_posinf_topk1", "pos_inf_score_invalidation",
        "duplicate_shortlist_ids", "duplicate_shortlist_ids_tight_topk", "out_of_range_ids_and_pred",
        "token_zero_kept_and_padded", "inactive_duplicate_stale_slots", "rng_offset_wrap",
    )

    for phase, mode in enumerate(modes):
        features, unary, ids, initial_pred = base_features.clone(), base_unary.clone(), base_ids.clone(), base_pred.clone()
        state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=gen, dtype=torch.int32, device=device))
        _set_params(state)
        state.generation.fill_(7)
        state.status.fill_(RUNNING)
        state.top_k.fill_(20)
        state.grammar_mask.fill_(-1)
        state.grammar_enabled.zero_()
        slots.copy_(torch.arange(batch, dtype=torch.int32, device=device))
        gens.fill_(7)
        live.fill_(batch)
        base_offset.fill_(phase * 16)
        _apply_mode(
            mode, state=state, slots=slots, gens=gens, live=live, base_offset=base_offset,
            features=features, unary=unary, ids=ids, initial_pred=initial_pred,
            gen=gen, vocab=vocab, support=support, batch=batch, depth=depth,
        )

        ref_state = _run_reference_chain(
            proposals, block, selector, features=features, unary=unary, ids=ids, initial_pred=initial_pred,
            slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
        )

        # 1. Scatter [D, B, 64] mode matches reference bit-for-bit (<= 4 FP32 ULPs on probs).
        cand_state = block.begin(device)
        assert can_fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, cand_state,
        )
        fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, cand_state,
        )
        torch.cuda.synchronize()
        assert torch.equal(cand_state["valid"], ref_state["valid"]) and torch.equal(cand_state["sampled"], ref_state["sampled"]), mode
        assert torch.equal(cand_state["support_ids"], ref_state["support_ids"]), mode
        torch.testing.assert_close(cand_state["support_probabilities"], ref_state["support_probabilities"], atol=1e-6, rtol=1e-6)
        assert (cand_state["support_probabilities"].view(torch.int32) - ref_state["support_probabilities"].view(torch.int32)).abs().max().item() <= 4

        # 2. Compact deduplicated [B, D, S] mode with active/limits matches finish(write_dense=False).
        active = torch.ones((batch,), dtype=torch.bool, device=device)
        limits = torch.full((batch,), depth + 1, dtype=torch.int32, device=device)
        if batch > 1:
            active[-1] = False
        limits[0] = max(1, depth)
        ref_drafts, ref_valid, ref_sampled = (
            torch.empty((batch, depth), dtype=torch.int64, device=device),
            torch.empty((batch, depth), dtype=torch.bool, device=device),
            torch.empty((batch,), dtype=torch.int64, device=device),
        )
        ref_sids, ref_sprobs = block.finish(ref_state, ref_drafts, None, ref_valid, ref_sampled, active, limits, write_dense=False)

        c_drafts, c_valid = torch.empty_like(ref_drafts), torch.empty_like(ref_valid)
        c_state = compact_block.begin(device, drafts=c_drafts, valid=c_valid)
        assert can_fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset,
            c_state, active=active, limits=limits, compact=True,
        )
        fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset,
            c_state, active=active, limits=limits, compact=True,
        )
        c_sids, c_sprobs = compact_block.finish(c_state, c_drafts, None, c_valid, ref_sampled, active, limits)
        torch.cuda.synchronize()
        assert torch.equal(c_drafts, ref_drafts) and torch.equal(c_valid, ref_valid) and torch.equal(c_sids, ref_sids[:, :, :support]), mode
        torch.testing.assert_close(c_sprobs.sum(-1), torch.ones((batch, depth), device=device), atol=1e-5, rtol=1e-5)
        ref_dense = torch.zeros((batch, depth, vocab), dtype=torch.float32, device=device).scatter_add_(2, ref_sids, ref_sprobs)
        c_dense = torch.zeros((batch, depth, vocab), dtype=torch.float32, device=device).scatter_add_(2, c_sids, c_sprobs)
        torch.testing.assert_close(c_dense, ref_dense, atol=1e-6, rtol=1e-6)

        # 3. Scatter mode with HAS_ACTIVE_LIMITS=True masks OutValid while keeping support payloads intact.
        if mode == "default_topk20":
            masked_state = block.begin(device)
            assert can_fused_selector_draft_walk(
                selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset,
                masked_state, active=active, limits=limits, compact=False,
            )
            fused_selector_draft_walk(
                selector.weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset,
                masked_state, active=active, limits=limits, compact=False,
            )
            torch.cuda.synchronize()
            step_range = torch.arange(depth, device=device)[:, None]
            expected_valid = ref_state["valid"] & active[None, :] & (step_range < (limits[None, :] - 1))
            assert torch.equal(masked_state["valid"], expected_valid)
            assert torch.equal(masked_state["sampled"], ref_state["sampled"])
            assert torch.equal(masked_state["support_ids"], ref_state["support_ids"])
            torch.testing.assert_close(masked_state["support_probabilities"], ref_state["support_probabilities"], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("batch,depth,pre_sliced", [(1, 7, True), (8, 5, True), (32, 7, True), (4, 5, False)])
@torch.no_grad()
def test_fused_walk_random_weights_cuda_graph_zero_alloc_and_mutations(batch, depth, pre_sliced):
    """Random BF16 codebooks (R=256, K=16) match reference, feed S_d=16 verify, mutate outputs only, and replay with 0 allocs."""
    from hyperflare_recipes.components.draft_sampling import (
        DRAFT_CANDIDATES, PreparedDraftBlockBroadcast, _fused_selector_draft_walk, _fused_walk_launch_config, fused_selector_draft_walk,
    )
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import PreparedSparseChainVerification
    from ignition.components.sampling import RUNNING
    from ignition.preparation.compilation import compile_forward
    from tests.components._triton_test_support import (
        assert_cuda_graph_zero_alloc_replay,
        triton_mutated_tensors,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(9300 + batch * 11 + depth)
    vocab, support, rank_dim, block_size = 4096, 16, 256, 8
    pred_w = (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    succ_w = (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    selector = _make_selector(pred_w, succ_w, support)
    cap = max(batch, 32)
    state, slots, gens, live, seed, base_offset = _make_state(device, vocab, batch, capacity=cap, gen_id=5, seed_off=77)

    positions = depth if pre_sliced else block_size
    full_features = torch.randn((batch, positions, rank_dim), dtype=torch.bfloat16, device=device)
    full_unary = torch.randn((batch, positions, support), dtype=torch.float32, device=device) * 4.0
    full_ids = torch.randint(0, vocab, (batch, positions, support), dtype=torch.int64, device=device)
    initial_pred = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)
    sl = slice(None) if pre_sliced else slice(1, 1 + depth)
    step_features, step_unary, step_ids = full_features[:, sl], full_unary[:, sl], full_ids[:, sl]

    proposals, block = _build_reference_chain(
        batch=batch, depth=depth, vocab=vocab, support=support,
        state=state, slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )
    ref_state = _run_reference_chain(
        proposals, block, selector, features=step_features.contiguous(), unary=step_unary.contiguous(),
        ids=step_ids.contiguous(), initial_pred=initial_pred,
        slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )

    drafts = torch.empty((batch, depth), dtype=torch.int64, device=device)
    valid = torch.empty((batch, depth), dtype=torch.bool, device=device)
    active = torch.ones((batch,), dtype=torch.bool, device=device)
    limits = torch.full((batch,), depth + 1, dtype=torch.int32, device=device)
    c_block = PreparedDraftBlockBroadcast(
        (), drafts, None, valid, torch.empty((batch,), dtype=torch.int64, device=device),
        runtime=None, session=None, coordinator=None, name="compact.graph",
        write_dense=False, support_width=support, compact=True,
    )
    out_state = c_block.begin(device, drafts=drafts, valid=valid)

    def run_fused():
        fused_selector_draft_walk(
            selector.weights, step_features, step_unary, step_ids, initial_pred,
            state, slots, gens, live, seed, base_offset, out_state, active=active, limits=limits, compact=True,
        )

    compiled = compile_forward(run_fused)
    compiled()
    assert valid.all() and torch.equal(valid, ref_state["valid"].T)
    cand_dense = torch.zeros((batch, depth, vocab), dtype=torch.float32, device=device).scatter_add_(2, out_state["support_ids"], out_state["support_probabilities"])
    ref_dense = torch.zeros((depth, batch, vocab), dtype=torch.float32, device=device).scatter_(2, ref_state["support_ids"], ref_state["support_probabilities"]).permute(1, 0, 2)
    torch.testing.assert_close(cand_dense.sum(-1), torch.ones((batch, depth), device=device), atol=1e-5, rtol=1e-5)
    matched = torch.ones((batch,), dtype=torch.bool, device=device)
    for t in range(depth):
        if matched.any():
            torch.testing.assert_close(cand_dense[matched, t], ref_dense[matched, t], atol=2e-3, rtol=2e-3)
        matched &= drafts[:, t] == ref_state["sampled"][t]

    # Compact finish on TP=1 launches zero CUDA kernels and feeds S_d=16 sparse verification directly.
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        sids, sprobs = c_block.finish(out_state, drafts, None, valid, torch.empty((batch,), dtype=torch.int64, device=device), active, limits)
        torch.cuda.synchronize()
    assert not [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]

    rng = SpeculativeRngState.allocate(device, capacity=cap)
    rng.generation.fill_(5)
    t_ids = torch.zeros((batch, depth + 1, 32), dtype=torch.int64, device=device)
    t_probs = torch.zeros((batch, depth + 1, 32), dtype=torch.float32, device=device)
    t_probs[:, :, 0] = 1.0
    verify = PreparedSparseChainVerification(
        sids, sprobs, drafts, t_ids, t_probs, state, slots, gens, live, rng=rng, draft_valid=valid, token_limits=limits,
    )
    verify.prepare()
    assert verify().valid.all()

    assert_cuda_graph_zero_alloc_replay(
        compiled,
        outputs=tuple(out_state.values()),
        reset=lambda: [t.zero_() for t in out_state.values()],
        check_determinism=True,
    )

    if batch == 1 and pre_sliced:
        br, _ = _fused_walk_launch_config(rank_dim)
        for compact_flag, has_al, k_out, st in ((False, False, DRAFT_CANDIDATES, block.begin(device)), (True, True, support, out_state)):
            args = (
                pred_w, succ_w, step_features, step_unary, step_ids, initial_pred,
                state.histogram, slots, gens, live, state.generation, state.status,
                state.top_k, state.parameters, state.grammar_mask, state.grammar_enabled,
                seed, base_offset, active if has_al else state.grammar_enabled, limits if has_al else slots,
                st["support_ids"], st["support_probabilities"], st["sampled"], st["valid"],
                pred_w.stride(0), succ_w.stride(0), step_features.stride(0), step_features.stride(1),
                step_unary.stride(0), step_unary.stride(1), step_ids.stride(0), step_ids.stride(1),
                state.histogram.stride(0), state.grammar_mask.stride(0),
                vocab, vocab, vocab, cap, batch, 2, depth, 8, support, 16, k_out, rank_dim, br,
                RUNNING, has_al, compact_flag,
            )
            mutated = triton_mutated_tensors(_fused_selector_draft_walk, args)
            assert mutated == {"OutSupportIds", "OutSupportProbs", "OutSampled", "OutValid"}


class _WalkAOTModule:
    def __init__(self, weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, block_state, active, limits, compact):
        self.weights, self.features, self.unary, self.ids, self.initial_pred = weights, features, unary, ids, initial_pred
        self.state, self.slots, self.gens, self.live = state, slots, gens, live
        self.seed, self.base_offset, self.block_state = seed, base_offset, block_state
        self.active, self.limits, self.compact = active, limits, compact

    def __call__(self):
        from hyperflare_recipes.components.draft_sampling import fused_selector_draft_walk

        fused_selector_draft_walk(
            self.weights, self.features, self.unary, self.ids, self.initial_pred,
            self.state, self.slots, self.gens, self.live, self.seed, self.base_offset, self.block_state,
            active=self.active, limits=self.limits, compact=self.compact,
        )


@pytest.mark.parametrize("compact", [False, True])
@torch.no_grad()
def test_fused_walk_tp_aot_guards_match_across_ranks(compact):
    """Fused walk compiled via aot_compile shares guards cleanly across distinct TP rank objects."""
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES, PreparedDraftBlockBroadcast
    from tests.components._triton_test_support import compile_and_check_aot_guards

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, depth, vocab, support, rank_dim = 4, 5, 1024, 16, 256

    def build_rank(seed_val):
        torch.manual_seed(seed_val)
        weights = {
            "predecessor": torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1,
            "successor": torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1,
        }
        features = torch.randn((batch, depth, rank_dim), dtype=torch.bfloat16, device=device)
        unary = torch.randn((batch, depth, support), dtype=torch.float32, device=device)
        ids = torch.randint(0, vocab, (batch, depth, support), dtype=torch.int64, device=device)
        initial_pred = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)
        state, slots, gens, live, seed, base_offset = _make_state(device, vocab, batch, capacity=batch, gen_id=1, seed_off=55)
        layout = PreparedDraftBlockBroadcast.broadcast_layout(
            batch, depth, support_width=support if compact else DRAFT_CANDIDATES, compact=compact,
        )
        block_state = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in layout.items()}
        active = torch.ones((batch,), dtype=torch.bool, device=device) if compact else None
        limits = torch.full((batch,), depth + 1, dtype=torch.int32, device=device) if compact else None
        return _WalkAOTModule(weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, block_state, active, limits, compact)

    r0, r1 = build_rank(101), build_rank(202)
    aot = compile_and_check_aot_guards(r0, r1)
    aot(r0)
    aot(r1)
    assert r0.block_state["valid"].all() and r1.block_state["valid"].all()


@torch.no_grad()
def test_parallel_draft_round_compact_walk_prepare_and_propose():
    """PreparedParallelDraftRound skips per-step proposals and runs compact S_d=16 walk + verify."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast, fused_selector_draft_walk
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN, SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import PreparedSparseChainVerification
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(7331)
    batch, width, vocab, support, rank_dim = 4, 8, 512, 16, 128
    depth = width - 1
    state, slots, gens, live, _, base_offset = _make_state(device, vocab, batch, capacity=batch, gen_id=3)
    state.pending_token.copy_(torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device))
    inputs = BatchInputs.allocate(batch * width, 2, device, capacity=batch)
    inputs.live_rows.copy_(live)
    inputs.row_slot_ids[:batch].copy_(slots)
    inputs.row_generations[:batch].copy_(gens)
    inputs.query_lengths[:batch].fill_(width)
    inputs.page_tables.copy_(torch.arange(batch * 2, dtype=torch.int32, device=device).view(batch, 2))
    selector = _make_selector(
        (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous(),
        (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous(),
        support,
    )
    features = torch.randn((batch, depth, rank_dim), dtype=torch.bfloat16, device=device)
    unary = torch.randn((batch, depth, support), dtype=torch.float32, device=device) * 3.0
    ids = torch.randint(0, vocab, (batch, depth, support), dtype=torch.int64, device=device)
    draft_out = [(unary, ids), features]
    logits = torch.zeros((batch * width, vocab), dtype=torch.bfloat16, device=device)
    draft = type("_Draft", (), {
        "logit_pre_sliced": True, "selector_pre_sliced": True, "shortlist_output": True,
        "recurrent": None, "selector": selector,
        "__call__": lambda self, metadata: tuple(draft_out), "release_outputs": lambda self: None,
    })()
    decoder = SimpleNamespace(auxiliary=None, local_logits=logits, scratch=SimpleNamespace(logits=logits), release_outputs=lambda: None)
    scratch = SimpleNamespace(rows=lambda tokens, samples: SimpleNamespace(tokens=tokens, samples=samples))
    owner = SimpleNamespace(
        pool=SimpleNamespace(backing=torch.zeros((batch, 16), dtype=torch.uint8, device=device), memory_capacity=torch.tensor([batch, 64], device=device)),
        inputs=inputs, requests=state, completion=CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device),
        frame=torch.zeros((1,), dtype=torch.int32, device=device), sequence=torch.zeros((1,), dtype=torch.int64, device=device),
        rng=SpeculativeRngState.allocate(device, capacity=batch), tables=None, scratch=scratch, draft_scratch=scratch,
        session=None, workspace=None, page_tokens=64, block_size=width, logit_offset=1,
        collectives=dict(runtime=None, vocabulary_runtime=None, coordinator=None),
        weights=SimpleNamespace(shard=TensorParallelShard(0, 1), config=SimpleNamespace(draft=SimpleNamespace(noise_token=0))),
        forwards=SimpleNamespace(decoder=lambda *a, **kw: decoder, context=lambda *a, **kw: SimpleNamespace(functional=lambda: None), draft=lambda *a, **kw: draft, markov=None),
        markov_runtime=None, result_runtime=None, block_proposal_broadcast=True, vocabulary_top_k=32, target_topk_runtime=None, logprob_runtime=None,
        generation=torch.zeros((batch,), dtype=torch.int64, device=device), offset=torch.zeros((batch,), dtype=torch.int64, device=device),
    )

    round_op = PreparedParallelDraftRound(owner, batch, width, "test.compact")
    round_op.prepare()
    _, proposals, verify, _ = round_op.operations
    assert proposals == () and isinstance(round_op.proposal_block, PreparedDraftBlockBroadcast)
    assert round_op.proposal_block.compact is True and round_op.proposal_block.support_width == support
    assert isinstance(verify, PreparedSparseChainVerification) and verify.s_d == support

    proposal = round_op.propose(probabilities=None, advance_rng=False)
    ref_state = round_op.proposal_block.begin(device)
    fused_selector_draft_walk(
        selector.weights, features, unary, ids, state.pending_token[:batch], state, slots, gens, live,
        state.seed.view(torch.int64)[:batch] ^ DRAFT_RNG_DOMAIN, base_offset, ref_state,
        active=proposal.active, limits=torch.where(proposal.active, width, 0).int(), compact=True,
    )
    assert proposal.support_ids.shape == (batch, depth, support)
    assert torch.equal(proposal.drafts, ref_state["sampled"]) and torch.equal(proposal.valid, ref_state["valid"])
    assert torch.equal(proposal.support_ids, ref_state["support_ids"]) and torch.equal(proposal.support_probabilities, ref_state["support_probabilities"])

    draft_out[0] = (None, ids)
    with pytest.raises(ValueError, match="compact fused draft walk operands"):
        round_op.propose(probabilities=None, advance_rng=False)


@torch.no_grad()
def test_compact_block_broadcast_world_gt1_unpack_and_validation(monkeypatch):
    """Compact block broadcast unpacks rank-0 payloads in place and rejects invalid aliases or missing masks."""
    from types import SimpleNamespace
    import hyperflare_recipes.components.collectives as collectives
    from hyperflare_recipes.components.draft_sampling import (
        PreparedDraftBlockBroadcast,
        can_fused_selector_draft_walk,
        fused_selector_draft_walk,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, depth, support = 4, 7, 16
    rank0_ids = torch.randint(0, 512, (batch, depth, support), dtype=torch.int64, device=device)
    rank0_probs = torch.full((batch, depth, support), 1.0 / support, dtype=torch.float32, device=device)
    rank0_sampled = torch.randint(1, 512, (batch, depth), dtype=torch.int64, device=device)
    rank0_valid = torch.tensor(
        [[True, True, False, False, False, False, False]] * batch, dtype=torch.bool, device=device,
    )
    broadcast_calls = []

    class _FakeWorldBroadcast:
        def __init__(self, tensors, *, runtime, session, coordinator, name):
            assert runtime.world_size == 2
            assert len(tensors) == 4
            self.payload = (rank0_ids, rank0_probs, rank0_sampled, rank0_valid)

        def functional(self, *, session=None):
            return self

        def __call__(self, tensors):
            broadcast_calls.append(tuple(id(t) for t in tensors))
            for dst, src in zip(tensors, self.payload, strict=True):
                dst.copy_(src)

    monkeypatch.setattr(collectives, "PreparedBroadcast", _FakeWorldBroadcast)
    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    valid = torch.zeros((batch, depth), dtype=torch.bool, device=device)
    sampled_sentinel = torch.full((batch,), -99, dtype=torch.int64, device=device)
    active = torch.ones((batch,), dtype=torch.bool, device=device)
    limits = torch.full((batch,), depth + 1, dtype=torch.int32, device=device)

    block = PreparedDraftBlockBroadcast(
        (), drafts, None, valid, sampled_sentinel,
        runtime=SimpleNamespace(world_size=2), session=None, coordinator=None,
        name="compact.world2", write_dense=False, support_width=support, compact=True,
    )

    # Aliased begin() unpacks rank-0 payloads directly into drafts and valid in place without touching sampled.
    aliased = block.begin(device, drafts=drafts, valid=valid)
    assert aliased["sampled"] is drafts and aliased["valid"] is valid
    sup_ids, sup_probs = block.finish(aliased, drafts, None, valid, sampled_sentinel, active, limits)
    assert len(broadcast_calls) == 1
    assert broadcast_calls[0][2] == id(drafts) and broadcast_calls[0][3] == id(valid)
    assert torch.equal(drafts, rank0_sampled)
    assert torch.equal(valid, rank0_valid)
    assert torch.equal(sup_ids, rank0_ids)
    assert torch.equal(sup_probs, rank0_probs)
    assert torch.all(sampled_sentinel == -99)

    # Non-aliased begin() copies broadcasted sampled/valid back into drafts/valid.
    drafts.zero_()
    valid.zero_()
    fresh = block.begin("cuda")
    assert fresh["sampled"] is not drafts and fresh["valid"] is not valid
    block.finish(fresh, drafts, None, valid, sampled_sentinel, active, limits)
    assert torch.equal(drafts, rank0_sampled) and torch.equal(valid, rank0_valid)
    assert torch.all(sampled_sentinel == -99)

    # begin() rejects shape, dtype, device, and contiguity mismatches for aliased drafts/valid.
    with pytest.raises(ValueError, match="compact block proposal broadcast sampled"):
        block.begin(device, drafts=torch.zeros((batch, depth - 1), dtype=torch.int64, device=device))
    with pytest.raises(ValueError, match="compact block proposal broadcast sampled"):
        block.begin(device, drafts=torch.zeros((batch, depth), dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="compact block proposal broadcast sampled"):
        block.begin(device, drafts=torch.zeros((batch, depth), dtype=torch.int64, device="cpu"))
    with pytest.raises(ValueError, match="compact block proposal broadcast sampled"):
        block.begin(device, drafts=torch.zeros((depth, batch), dtype=torch.int64, device=device).T)
    with pytest.raises(ValueError, match="compact block proposal broadcast valid"):
        block.begin(device, valid=torch.zeros((batch, depth), dtype=torch.int8, device=device))

    # compact=True requires both active and limits in both guard and launch.
    vocab, rank_dim = 256, 64
    weights = {
        "predecessor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16, device=device),
        "successor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16, device=device),
    }
    features = torch.zeros((batch, depth, rank_dim), dtype=torch.bfloat16, device=device)
    unary = torch.zeros((batch, depth, support), dtype=torch.float32, device=device)
    ids = torch.zeros((batch, depth, support), dtype=torch.int64, device=device)
    initial_pred = torch.zeros((batch,), dtype=torch.int64, device=device)
    state, slots, gens, live, seed, base_offset = _make_state(device, vocab, batch, capacity=batch)
    walk_args = (weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, aliased)
    assert not can_fused_selector_draft_walk(*walk_args, compact=True)
    assert not can_fused_selector_draft_walk(*walk_args, active=active, limits=None, compact=True)
    assert can_fused_selector_draft_walk(*walk_args, active=active, limits=limits, compact=True)
    with pytest.raises(ValueError, match="requires active and limits"):
        fused_selector_draft_walk(*walk_args, compact=True)

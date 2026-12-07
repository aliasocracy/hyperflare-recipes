"""Batched unary shortlists preserve sequential predecessor corrections."""
import os

import pytest
import torch

from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1', reason='requires assigned CUDA GPU')


@pytest.mark.parametrize('batch', [1, 2, 4, 8])
@torch.no_grad()
def test_batched_shortlist_mutable_graph(batch):
    _check_shortlist_replay(batch, compiled_control=False)


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@torch.no_grad()
def test_batched_shortlist_compiled_control(batch):
    _check_shortlist_replay(batch, compiled_control=True)


def _check_shortlist_replay(batch, *, compiled_control):
    torch.manual_seed(913)
    vocab, width, rank = 248320, 8, 256
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = 16
    selector.weights = {name: torch.randn((vocab, rank), device='cuda', dtype=torch.bfloat16)
                        for name in ('predecessor', 'successor')}
    selector.projected = torch.randn((batch, width, rank), device='cuda', dtype=torch.bfloat16)
    selector.unary = torch.empty((batch, width, 16), device='cuda', dtype=torch.float32)
    selector.ids = torch.empty((batch, width, 16), device='cuda', dtype=torch.int64)
    source = torch.empty((batch, width, vocab), device='cuda', dtype=torch.float32)
    predecessor = torch.arange(batch, device='cuda', dtype=torch.int64)
    output = torch.empty((batch, width - 1, vocab), device='cuda', dtype=torch.float32)
    reference = torch.empty_like(output)

    def forward():
        selector.prepare_shortlists(source)
        for position in range(1, width):
            selector.apply_shortlist(output[:, position - 1], predecessor, position)

    source.normal_()
    compiled = compile_forward(forward)
    compiled()
    def sequential():
        for position in range(1, width):
            logits = reference[:, position - 1]
            logits.copy_(source[:, position])
            selector(logits, predecessor, position)
    control = compile_forward(sequential) if compiled_control else None
    if control is not None:
        control()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
        if control is not None:
            control()
    for mode in ('random', 'ties', 'zeros', 'infinity', 'nan', 'random'):
        source.normal_()
        if mode == 'ties':
            source.round_()
        elif mode == 'zeros':
            source.zero_()
        elif mode in ('infinity', 'nan'):
            source[..., :20] = float('inf') if mode == 'infinity' else float('nan')
        selector.projected.normal_()
        predecessor.add_(7)
        before = torch.cuda.memory_stats()['allocation.all.allocated']
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()['allocation.all.allocated'] == before
        if compiled_control:
            torch.testing.assert_close(output, reference, rtol=0, atol=0, equal_nan=True)
            continue
        ulp = torch.zeros_like(reference)
        for position in range(1, width):
            logits = source[:, position].clone()
            unary, ids = logits.topk(16, dim=-1, sorted=False)
            coded = selector.weights["predecessor"][predecessor] * selector.projected[:, position]
            correction = torch.bmm(selector.weights["successor"][ids], coded.unsqueeze(-1)).squeeze(-1)
            logits.fill_(-torch.inf)
            logits.scatter_(1, ids, unary + correction.float())
            reference[:, position - 1].copy_(logits)
            corr_abs = correction.abs()
            corr_ulp = (torch.nextafter(corr_abs, torch.full_like(corr_abs, torch.inf)) - corr_abs).float()
            step_ulp = torch.zeros_like(logits)
            step_ulp.scatter_(1, ids, corr_ulp)
            ulp[:, position - 1].copy_(step_ulp)
        # Inductor max-autotune can select a Triton bmm kernel whose FP32 reduction order differs
        # from eager cuBLAS bmm, shifting BF16 output rounding by at most 1 BF16 ULP at half-way
        # ties; compiled_control=True above enforces bit-exact batched-vs-sequential equality.
        assert torch.equal(output == -torch.inf, reference == -torch.inf)
        assert torch.equal(torch.isposinf(output), torch.isposinf(reference))
        assert torch.equal(torch.isnan(output), torch.isnan(reference))
        finite = torch.isfinite(reference)
        ref_finite = reference[finite]
        ref_abs = ref_finite.abs()
        fp32_ulp = torch.nextafter(ref_abs, torch.full_like(ref_abs, torch.inf)) - ref_abs
        assert torch.all((output[finite] - ref_finite).abs() <= ulp[finite] + fp32_ulp)


@torch.no_grad()
def test_selector_clamps_out_of_bounds_predecessor_and_colliding_ids_cuda_graph():
    """Out-of-range predecessors and colliding boundary shortlist IDs stay bounds-safe under CUDA graph replay."""
    torch.manual_seed(421)
    batch, block, top_k, vocab, rank = 4, 2, 4, 128, 32
    device = torch.device("cuda:0")
    selector = object.__new__(PreparedCandidateSelector)
    selector.top_k = top_k
    selector.weights = {
        name: torch.randn((vocab, rank), device=device, dtype=torch.bfloat16)
        for name in ("predecessor", "successor")
    }
    features = torch.randn((batch, block, rank), device=device, dtype=torch.bfloat16)
    selector.projected = features
    unary = torch.randn((batch, block, top_k), device=device, dtype=torch.float32)
    ids = torch.zeros((batch, block, top_k), device=device, dtype=torch.int64)
    predecessor = torch.zeros((batch,), device=device, dtype=torch.int64)
    logits_inplace = torch.zeros((batch, vocab), device=device, dtype=torch.float32)
    logits_func_in = torch.zeros((batch, vocab), device=device, dtype=torch.float32)
    logits_func_out = torch.zeros((batch, vocab), device=device, dtype=torch.float32)
    scored_out = torch.zeros((batch, top_k), device=device, dtype=torch.float32)

    def forward():
        scored_out.copy_(selector.score_shortlist(predecessor, 1, features, unary, ids))
        selector._correct(logits_inplace, predecessor, 1, unary[:, 1], ids[:, 1])
        logits_func_out.copy_(
            selector._functional_correct(logits_func_in, predecessor, 1, features[:, 1], unary[:, 1], ids[:, 1])
        )

    compiled = compile_forward(forward)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    cases = [
        (
            torch.tensor([3, 5, -1, vocab], device=device, dtype=torch.int64),
            torch.tensor(
                [
                    [0, -1, vocab - 1, vocab],   # colliding valid 0 + -1, valid vocab-1 + vocab
                    [-2, 7, vocab + 5, 11],      # no valid token 0; column 0 must stay -inf
                    [0, 1, 2, 3],                # invalid predecessor (-1) -> all -inf
                    [4, 5, 6, 7],                # invalid predecessor (vocab) -> all -inf
                ],
                device=device,
                dtype=torch.int64,
            ),
        ),
        (
            torch.tensor([9, 12, 15, -5], device=device, dtype=torch.int64),
            torch.tensor(
                [
                    [vocab, 0, -1, 13],          # invalid before and after valid 0
                    [vocab - 1, vocab, 2, -3],   # valid vocab-1 before vocab
                    [-1, -2, vocab, vocab + 1],  # all IDs invalid -> all -inf
                    [0, 1, 2, 3],                # invalid predecessor (-5) -> all -inf
                ],
                device=device,
                dtype=torch.int64,
            ),
        ),
    ]
    for pred_case, ids_case in cases:
        predecessor.copy_(pred_case)
        ids[:, 1].copy_(ids_case)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        assert torch.equal(logits_inplace, logits_func_out)
        for row in range(batch):
            p = int(pred_case[row])
            expected_row = torch.full((vocab,), -torch.inf, device=device, dtype=torch.float32)
            expected_scored = torch.full((top_k,), -torch.inf, device=device, dtype=torch.float32)
            if 0 <= p < vocab:
                coded = selector.weights["predecessor"][p] * features[row, 1]
                for col in range(top_k):
                    tok = int(ids_case[row, col])
                    if 0 <= tok < vocab:
                        val = unary[row, 1, col] + torch.dot(
                            selector.weights["successor"][tok], coded
                        ).float()
                        expected_scored[col] = val
                        expected_row[tok] = val
            torch.testing.assert_close(scored_out[row], expected_scored, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(logits_inplace[row], expected_row, rtol=1e-3, atol=1e-3)
            # Every column outside valid tokens must be exact -inf.
            assert torch.equal(logits_inplace[row] == -torch.inf, expected_row == -torch.inf)
    graph.reset()

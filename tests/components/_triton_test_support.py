# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CUDA Triton test helpers for mutation analysis, AOT guards, and CUDA graph replay."""

from contextlib import nullcontext

import torch


def triton_mutated_tensors(
    kernel,
    args=None,
    *,
    constants: dict | None = None,
    tensors: dict | None = None,
    options: dict | None = None,
) -> set[str]:
    """Return the set of Triton kernel parameter names reported as mutated by Inductor."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    if args is not None:
        bound = dict(zip(kernel.arg_names, args, strict=options is None))
        const_map = {name: val for name, val in bound.items() if not isinstance(val, torch.Tensor)}
        tensor_map = {name: val for name, val in bound.items() if isinstance(val, torch.Tensor)}
    else:
        const_map = dict(constants or {})
        tensor_map = dict(tensors or {})
    if options:
        const_map.update({name: val for name, val in options.items() if name in kernel.arg_names})
    return set(
        get_mutated_tensors(
            kernel_side_table.add_kernel(kernel),
            kernel_side_table.add_constant_args(const_map),
            tensor_map,
            {},
        )
    )


def traced_mutated_tensors(fn) -> list[set[str]]:
    """Trace ``fn`` with fake tensors and return mutated operand sets for every Triton call."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors
    from torch.fx.experimental.proxy_tensor import make_fx

    traced = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True)()
    nodes = [
        node
        for node in traced.graph.nodes
        if node.target is torch.ops.higher_order.triton_kernel_wrapper_mutation
    ]
    return [
        set(
            get_mutated_tensors(
                node.kwargs["kernel_idx"],
                node.kwargs["constant_args_idx"],
                torch.fx.map_arg(node.kwargs["kwargs"], lambda arg: arg.meta["val"]),
                node.kwargs["tma_descriptor_metadata"],
            )
        )
        for node in nodes
    ]


def _call_aot_runner(runner):
    return runner()


def compile_and_check_aot_guards(rank0, rank1, fn=_call_aot_runner):
    """Compile ``fn(rank0)`` via ``aot_compile`` and assert identical guards accept both ranks."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable

    compiled = torch.compile(
        fn,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((rank0,), {}))
    assert compiled.guard_check(rank0)
    assert compiled.guard_check(rank1)
    return compiled


def assert_cuda_graph_zero_alloc_replay(
    fn,
    outputs=(),
    *,
    reset=None,
    capture_context=None,
    check_determinism: bool = False,
):
    """Capture ``fn`` in a CUDA graph, replay with zero allocations, and optionally check determinism."""
    graph = torch.cuda.CUDAGraph()
    ctx = nullcontext() if capture_context is None else capture_context
    with ctx, torch.cuda.graph(graph):
        fn()
    try:
        if reset is not None:
            reset()
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
        if check_determinism and outputs:
            first = tuple(tensor.clone() for tensor in outputs)
            if reset is not None:
                reset()
            graph.replay()
            torch.cuda.synchronize()
            for current, baseline in zip(outputs, first, strict=True):
                assert torch.equal(current, baseline)
    finally:
        graph.reset()

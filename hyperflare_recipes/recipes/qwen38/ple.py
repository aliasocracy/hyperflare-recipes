# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact PLE row delivery and prepared n-gram residual contribution."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields

import torch
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import ple_embedding, short_conv
from b12x.sequence.short_conv import short_conv_out
from safetensors import safe_open

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from ignition.progress import phase
from .checkpoint_schema import PLE_PREFIX, TEXT_PREFIX
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

PLE_LAYER_PREFIX = f"{TEXT_PREFIX}.layers.1.ple"
TABLE_ROWS = 320001536
ROWS_PER_PLANE = 2500012
TABLE_BYTES = TABLE_ROWS * 90


def _supports_advisory_prefetch() -> bool:
    from ignition.components.ngram_delivery import PreparedPLELookup

    return hasattr(PreparedPLELookup, "publish_lookahead")


@dataclass(frozen=True)
class LookaheadInputs:
    """Upcoming prefill-chunk token window consumed by graph-driven advisory prefetch."""

    lookahead_token_ids: torch.Tensor
    lookahead_query_lengths: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, capacity: int, device) -> LookaheadInputs:
        return cls(
            torch.zeros(tokens, dtype=torch.int64, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            "lookahead_token_ids": self.lookahead_token_ids,
            "lookahead_query_lengths": self.lookahead_query_lengths,
        }


def _read_small(manifest: CheckpointManifest, name: str) -> torch.Tensor:
    metadata = manifest.tensors[name]
    if metadata.nbytes > 1024:
        raise ValueError(f"{name} exceeds the PLE geometry/scalar read limit")
    from ignition.preparation.checkpoint_source import read_small_tensor, source_for

    if source_for(manifest.snapshot) is not None:
        return read_small_tensor(manifest, name, limit=1024)
    with safe_open(
        manifest.snapshot / metadata.shard, framework="pt", device="cpu"
    ) as source:
        view = source.get_slice(name)
        if (
            tuple(view.get_shape()) != metadata.shape
            or view.get_dtype() != metadata.dtype
        ):
            raise ValueError(f"{name} metadata changed after checkpoint inspection")
        return source.get_tensor(name).clone()


def _caps(config: dict, device, tokens: int, sequences: int, *, rank=0, world_size=1):
    eos = config["eos_token_id"]
    return ple_embedding.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=sequences,
        vocab_size=config["vocab_size"],
        eos_token_id=eos[0] if isinstance(eos, list) else eos,
        max_order=config["ngram_size"],
        heads_per_order=config["heads_per_ngram"],
        dense_layer_ordinal=0,
        base_table_size=config["ngram_vocab_size_base"],
        embedding_dim=config["ple_embed_dim"],
        tp_size=world_size,
        tp_rank=rank,
        table_alignment=config["make_ngram_vocab_size_divisible_by"],
        quant_mode="nvfp4_group16",
        table_memory="io_uring",
    )


def table_layout(manifest: CheckpointManifest, device, *, rank=0, world_size=1):
    """Validate exact checkpoint geometry without allocating its table."""
    g = manifest.geometry
    config = json.loads((manifest.snapshot / "config.json").read_text())["text_config"]
    caps = _caps(config, torch.device(device), 1, 1, rank=rank, world_size=world_size)
    geometry = ple_embedding.compute_geometry(
        caps,
        prime_sizes=_read_small(manifest, f"{PLE_PREFIX}.ngram_heads_vocab_sizes"),
        table_offsets=_read_small(manifest, f"{PLE_PREFIX}.ngram_heads_offsets"),
        multipliers=_read_small(manifest, f"{PLE_PREFIX}.layer_multipliers"),
    )
    layout = ple_embedding.storage_layout(caps, geometry=geometry)
    if (
        layout.weight_shape != (g.ple_table_rows // world_size, g.ple_packed_width)
        or layout.weight_scale_shape != (g.ple_table_rows // world_size, g.ple_scale_width)
    ):
        raise ValueError(
            f"PLE checkpoint requires {g.ple_table_planes} packed planes totaling {g.ple_table_rows} rows"
        )
    return config, layout


@dataclass
class PLETable:
    config: dict
    layout: ple_embedding.TableLayout
    geometry: ple_embedding.GeometryTensors
    scale: torch.Tensor
    weights: torch.Tensor
    scales: torch.Tensor
    hashes: torch.Tensor
    mailbox: object
    ready: object
    sources: tuple
    global_scale: float
    sequence: torch.Tensor | None = None
    timings: object = None
    prefetch_mailbox: object = None

    @classmethod
    def load(cls, manifest, device, *, tokens, progress=None, host_allocator=None):
        from b12x.sequence import MappedHostAllocation
        from ignition.preparation.runtime_core import FileSource
        from ignition.preparation.persistent import persistent_empty

        device = torch.device(device)
        g = manifest.geometry
        config, layout = table_layout(manifest, device)
        scale = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.weight_scale_2")
        if scale.dtype != torch.float32 or scale.shape != (1,) or not bool(torch.isfinite(scale).all() & (scale > 0).all()):
            raise ValueError("PLE global scale must be a finite positive FP32 scalar")
        sources = []
        with phase(progress, "Prepare embedding tables") as stage:
            for suffix, columns, dtype in (
                ("weight", g.ple_packed_width, "U8"),
                ("weight_scale", g.ple_scale_width, "F8_E4M3"),
            ):
                plane = []
                for shard in range(g.ple_table_planes):
                    name = f"{PLE_PREFIX}.ngram_embedding.shard_{shard}.{suffix}"
                    metadata = manifest.tensors[name]
                    if metadata.shape != (g.ple_rows_per_plane, columns) or metadata.dtype != dtype:
                        raise ValueError(f"{name}: invalid PLE table geometry or dtype")
                    plane.append(FileSource(manifest.snapshot / metadata.shard, metadata.offset, metadata.nbytes))
                sources.append(tuple(plane))
            heads = layout.caps.head_count
            shape = (tokens * heads + 1,)
            mailbox = (MappedHostAllocation(shape, torch.int64, device) if host_allocator is None
                       else host_allocator("ple_requests", shape, torch.int64))
            prefetch_mailbox = None
            try:
                mailbox.host_view.zero_()
                if _supports_advisory_prefetch():
                    prefetch_shape = (tokens * heads + 2,)
                    prefetch_mailbox = (
                        MappedHostAllocation(prefetch_shape, torch.int64, device)
                        if host_allocator is None
                        else host_allocator("ple_prefetch", prefetch_shape, torch.int64)
                    )
                    prefetch_mailbox.host_view.zero_()
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(device))
                table = cls(config, layout, ple_embedding.allocate_geometry(layout.geometry, device=device,
                    allocate=persistent_empty),
                    persistent_empty(scale.shape, scale.dtype, device).copy_(scale),
                    torch.zeros((tokens * heads, g.ple_packed_width), dtype=torch.uint8, device=device),
                    torch.zeros((tokens * heads, g.ple_scale_width), dtype=torch.uint8, device=device),
                    torch.full((tokens, heads), -1, dtype=torch.int64, device=device), mailbox, ready, tuple(sources),
                    float(scale.item()), prefetch_mailbox=prefetch_mailbox)
            except BaseException:
                if prefetch_mailbox is not None:
                    prefetch_mailbox.close()
                mailbox.close()
                raise
            stage.update(f"{g.ple_table_bytes / (1 << 30):.1f} GiB table")
        return table

    def buffers(self):
        return dict(ple_weights=self.weights, ple_scales=self.scales, ple_hashes=self.hashes,
                    ple_requests=self.mailbox.device_view,
                    **({"ple_prefetch": self.prefetch_mailbox.device_view} if self.prefetch_mailbox is not None else {}),
                    **self.timings.buffers())

    def events(self):
        return {"ple_ready": self.ready.cuda_event}

    def export_metadata(self):
        """Describe compact hash geometry and checkpoint spans for native publication."""
        hashes = dict(method="EOS_XOR_MODULO", orders=[order for order in range(2, self.config["ngram_size"] + 1)
                      for _ in range(self.config["heads_per_ngram"])])
        for name in ("multipliers", "prime_sizes", "table_offsets"):
            target = {"prime_sizes": "primes", "table_offsets": "offsets"}.get(name, name)
            hashes[target] = list(getattr(self.layout.geometry, name))
        weight_shape = getattr(self.layout, "weight_shape", None)
        caps = self.layout.caps
        if weight_shape is not None:
            table_rows = weight_shape[0] * getattr(caps, "tp_size", 1)
            embedding_width = caps.embedding_dim // caps.head_count
        else:
            table_rows = TABLE_ROWS
            embedding_width = 160
        table = dict(layer=1, rows=table_rows, embedding_width=embedding_width, scale_block=16,
            encoding="NVFP4_E4M3_GLOBAL", weight_buffer="ple_weights", scale_buffer="ple_scales",
            hash_buffer="ple_hashes", ready_event="ple_ready", request_buffer="ple_requests",
            **({"prefetch_buffer": "ple_prefetch"} if self.prefetch_mailbox is not None else {}),
            global_scale=self.global_scale, hash=hashes)
        for name, sources in zip(("weights", "scales"), self.sources, strict=True):
            table[name] = [dict(path=str(source.path), offset=source.offset, nbytes=source.nbytes)
                           for source in sources]
        return dict(pad_token_id=self.layout.caps.eos_token_id,
                    compressed_vocabulary=self.config["vocab_size"], tables=[table])

    def close(self):
        if self.prefetch_mailbox is not None:
            self.prefetch_mailbox.close()
        self.mailbox.close()


@dataclass(frozen=True)
class PLEMetadata:
    """Fixed device inputs for packed n-gram lookup and convolution history.

    ``committed_history`` contains each request's preceding two accepted token
    IDs, padded with the model's EOS ID. The complete model graph gathers it
    from persistent request history before lookup and updates that history after
    consuming tokens. PLE lookup itself only reads these packed rows.
    """

    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    committed_history: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(
        cls, tokens: int, sequences: int, device, *, eos_token_id: int = 248044
    ) -> PLEMetadata:
        if any(type(value) is not int or value <= 0 for value in (tokens, sequences)):
            raise ValueError("PLE token and sequence capacities must be positive")
        return cls(
            torch.full((tokens,), eos_token_id, dtype=torch.int64, device=device),
            torch.zeros((sequences + 1,), dtype=torch.int32, device=device),
            torch.full((sequences, 2), eos_token_id, dtype=torch.int64, device=device),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.bool, device=device),
            torch.ones((sequences,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class PLEScratch:
    embedding: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    gated: torch.Tensor
    normalized: torch.Tensor
    convolved: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device, *, hidden_size: int = 2560) -> PLEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("PLE token capacity must be positive")
        residual = 4 * hidden_size
        return cls(
            *(
                torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                for width in (hidden_size, residual, hidden_size, residual, residual, residual, residual)
            )
        )


def allocate_convolution_state(
    slots: int, device, *, speculative_tokens: int = 0, hidden_size: int = 2560
) -> torch.Tensor:
    if (
        type(slots) is not int
        or slots <= 0
        or type(speculative_tokens) is not int
        or speculative_tokens < 0
    ):
        raise ValueError(
            "PLE needs positive state capacity and nonnegative speculative capacity"
        )
    return torch.zeros(
        (slots, 4 * hidden_size, 9 + speculative_tokens), dtype=torch.bfloat16, device=device
    )


def _validate_geometry(module: torch.nn.Module) -> None:
    if (
        module.hidden_size not in (2048, 2560)
        or (module.hc_count, module.short_conv_state_len) != (4, 9)
    ):
        raise ValueError("PLE geometry requires four streams of width 2048 or 2560 and conv state length 9")
    hidden = module.hidden_size
    residual = 4 * hidden
    if (
        tuple(module.conv1d.weight.shape) != (residual, 1, 4)
        or module.conv1d.bias is not None
    ):
        raise ValueError(f"PLE requires unbiased width-{residual} kernel-4 convolution")
    allowed_dtypes = (torch.float32,) if hidden == 2560 else (torch.float32, torch.bfloat16)
    for name in ("norm_key", "norm_query", "norm_conv"):
        norm = getattr(module, name)
        if (
            norm.weight.shape != (residual,)
            or norm.weight.dtype not in allowed_dtypes
            or norm.group_size != hidden
        ):
            raise ValueError("PLE requires exact zero-centered group norm weights")


class PreparedPLE:
    """Recorded PLE lookup, BF16 projections, canonical gates, and convolution.

    Canonical normalization and gate tensor expressions preserve FP32 norm
    weights and the BF16 rounding of each gate operation. Their intermediates
    stay inside the complete forward graph. Exported contribution and history
    storage is caller-owned and remains valid across shared graph-pool replays.
    """

    def __init__(
        self,
        module,
        projections,
        source,
        scratch: PLEScratch,
        convolution_state,
        metadata: PLEMetadata,
        table: PLETable,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace=None,
        partitions=None,
        runtime=None,
        coordinator=None,
        lookahead_inputs=None,
    ):
        _validate_geometry(module)
        self.hidden_size = module.hidden_size
        self.residual_width = 4 * self.hidden_size
        if mode not in ("decode", "prefill"):
            raise ValueError("PLE graph mode must be decode or prefill")
        if (
            source.ndim not in (2, 3)
            or math.prod(source.shape[1:]) != self.residual_width
            or source.dtype != torch.bfloat16
            or not source.is_contiguous()
        ):
            raise ValueError(
                f"PLE source must be contiguous BF16 [tokens,{self.residual_width}] or [tokens,4,{self.hidden_size}]"
            )
        if source.ndim == 3 and tuple(source.shape[1:]) != (4, self.hidden_size):
            raise ValueError(f"PLE residual streams must have shape [tokens,4,{self.hidden_size}]")
        self.module, self.table, self.scratch, self.metadata = (
            module,
            table,
            scratch,
            metadata,
        )
        self.mode, self.source, self.state = mode, source, convolution_state
        self.tokens, self.device = source.shape[0], source.device
        if self.device != table.layout.caps.device or self.device.type != "cuda":
            raise ValueError("PLE table and graph operands must share a CUDA device")
        h, r = self.hidden_size, self.residual_width
        for field, width in zip(
            fields(scratch), (h, r, h, r, r, r, r)
        ):
            tensor = getattr(scratch, field.name)
            if (
                tuple(tensor.shape) != (self.tokens, width)
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"PLE scratch {field.name} has incompatible geometry")
        if (
            convolution_state.ndim != 3
            or convolution_state.shape[1] != r
            or convolution_state.shape[2] < 9
        ):
            raise ValueError(f"PLE convolution history requires [slots,{r},9+drafts]")
        if metadata.num_seqs.item() or metadata.num_tokens.item():
            raise ValueError("PLE preparation requires zero live counts")
        if set(projections) != {"key_proj", "value_proj"}:
            raise ValueError("PLE requires key_proj and value_proj BF16 weights")
        for parameter in (
            module.conv1d.weight,
            module.norm_key.weight,
            module.norm_query.weight,
            module.norm_conv.weight,
        ):
            if parameter.device != self.device:
                raise ValueError("canonical PLE parameters must share the graph device")
        sequences = metadata.query_start_loc.numel() - 1
        caps = _caps(table.config, self.device, self.tokens, sequences,
                     rank=table.layout.caps.tp_rank, world_size=table.layout.caps.tp_size)
        from hyperflare_recipes.components.collectives import readiness_barrier
        from ignition.components.ngram_delivery import PreparedPLELookup

        self.embedding_lookup = PreparedPLELookup(table, metadata, scratch.embedding, caps,
            session=session, name=f"{name}.embedding",
            barrier=readiness_barrier(self.device, runtime=runtime, session=session,
                                      coordinator=coordinator, name=f"{name}.embedding.readiness"))
        self.lookahead_inputs = lookahead_inputs
        self.prefetch_mailbox = (
            None if table.prefetch_mailbox is None else table.prefetch_mailbox.device_view
        )
        self.heads = table.layout.caps.head_count
        self.embedding_output = scratch.embedding
        self.key_projection = UnquantizedProjection(
            self.embedding_output,
            projections["key_proj"],
            scratch.key,
            session=session,
            name=f"{name}.key",
        )
        self.value_projection = UnquantizedProjection(
            self.embedding_output,
            projections["value_proj"],
            scratch.value,
            session=session,
            name=f"{name}.value",
        )
        self.partitions = partitions
        if partitions is None:
            args = {
                "x": scratch.normalized,
                "conv_weight": module.conv1d.weight.squeeze(1),
                "query_start_loc": metadata.query_start_loc,
                "state_slot_ids": metadata.convolution_slots,
                "state_is_fresh": metadata.fresh,
                "num_accepted_tokens": metadata.accepted_tokens,
                "num_seqs": metadata.num_seqs,
                "num_tokens": metadata.num_tokens,
                "conv_state": convolution_state,
                "out": scratch.convolved,
            }
            self.convolution_plan = short_conv.plan(
                short_conv.Caps(
                    device=self.device,
                    mode=mode,
                    channels=self.residual_width,
                    kernel_size=4,
                    dilation=3,
                    max_tokens=self.tokens,
                    max_seqs=sequences,
                    max_state_slots=convolution_state.shape[0],
                    max_speculative_tokens=convolution_state.shape[2] - 9,
                ),
                invocation=short_conv.invocation_from_tensors(**args),
            )
            self.convolution_binding = self._prepare_binding(
                self.convolution_plan,
                args,
                session,
                f"{name}.convolution",
                short_conv.bind,
                bind_plan=True,
                attribute="convolution_binding",
                workspace=workspace,
            )
        else:
            self.convolutions = tuple(PreparedPLEConvolution(module, part.scratch, convolution_state,
                part.metadata, mode=part.mode, session=session, name=f"{name}.{part.mode}", workspace=workspace)
                for part in partitions.parts)
        self.token_rows = torch.arange(
            self.tokens, dtype=torch.int32, device=self.device
        ).view(-1, 1)
        self.sequence_rows = torch.arange(
            sequences, dtype=torch.int32, device=self.device
        ).view(1, -1)

    def _prepare_binding(self, plan, args, session, name, public_bind, *,
                         attribute, bind_plan=False, workspace=None):

        def prepare_call(prepared):
            specs = plan.scratch_specs() if bind_plan else prepared.layout.scratch_specs()
            scratch = planned_scratch(specs, workspace)
            binding = prepared.bind(
                scratch=scratch, **args, **({"plan": plan} if bind_plan else {})
            )
            return PreparedCall(run=lambda: prepared.run(binding), owners=prime_owners(workspace, scratch, binding))

        declare(session, (plan.request(name=name, prepare_call=prepare_call),))

        def refresh():
            scratch = planned_scratch(plan.scratch_specs(), workspace)
            setattr(self, attribute, public_bind(plan, scratch=scratch, **args))
        setattr(self, attribute, None)

        register_finalizer(session, refresh, workspace=workspace)
        return getattr(self, attribute)

    def functional(self, *, session):
        self.embedding_lookup.functional(session=session)
        self.key_projection.functional(session=session)
        self.value_projection.functional(session=session)
        if self.partitions is not None:
            for convolution in self.convolutions:
                convolution.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        if self.partitions is None:
            self.convolution_scratch = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.convolution_binding.gathered_state, self.convolution_binding.request_ids))
            self.convolution_binding = None
        self.scratch = self.source = self.metadata = None
        self.embedding_output = self.partitions = None
        self.token_rows = self.sequence_rows = None

    def publish_lookahead(self, metadata) -> None:
        """Hash upcoming prompt tokens and publish advisory row IDs before the real mailbox."""
        if self.lookahead_inputs is None or self.prefetch_mailbox is None:
            return
        starts = metadata.query_start_loc[:-1].long()
        ends = metadata.query_start_loc[1:].long()
        lengths = (ends - starts).clamp(min=0)
        rows = starts.numel()
        device = starts.device
        la_tokens = self.lookahead_inputs.lookahead_token_ids[:self.tokens]
        la_lengths = torch.where(
            lengths > 0,
            self.lookahead_inputs.lookahead_query_lengths[:rows],
            0,
        ).clamp(0, self.tokens)
        la_ends = la_lengths.cumsum(0).clamp(max=self.tokens).to(torch.int32)
        la_qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), la_ends))
        # Separate 1-element tensors stay 16-byte aligned for ple_hash; pass the full
        # row count whenever active so _request_ids_kernel maps non-compacted la_qsl
        # slots to their true sequence row and cross-chunk history.
        la_num_tokens = la_ends[-1:].clone()
        la_num_seqs = torch.where(la_num_tokens > 0, rows, 0).to(torch.int32)
        la_live_rows = la_num_tokens.to(torch.int64) * self.heads
        columns = torch.arange(2, dtype=torch.int64, device=device)
        relative = lengths[:, None] + columns - 2
        indices = (starts[:, None] + relative).clamp(0, metadata.token_ids.numel() - 1)
        next_history = torch.where(
            relative >= 0,
            metadata.token_ids[indices],
            metadata.committed_history.gather(1, (relative + 2).clamp(0, 1)),
        )
        self.embedding_lookup.publish_lookahead(
            la_tokens, la_qsl, next_history, la_num_seqs, la_num_tokens,
            la_live_rows, self.prefetch_mailbox,
        )

    def __call__(self, source: torch.Tensor, metadata, partitions=None) -> torch.Tensor:
        h, r = self.hidden_size, self.residual_width
        embedding = self.embedding_lookup(source, metadata)
        key = self.module.norm_key(self.key_projection(embedding)).view(self.tokens, 4, h)
        value = self.value_projection(embedding)
        query = self.module.norm_query(source.view(self.tokens, r)).view(self.tokens, 4, h)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(h)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(1)).flatten(1)
        normalized = self.module.norm_conv(gated)
        token_rows = torch.arange(self.tokens, dtype=torch.int32, device=source.device).view(-1, 1)
        sequence_rows = torch.arange(metadata.query_start_loc.numel() - 1, dtype=torch.int32, device=source.device).view(1, -1)
        live = ((token_rows >= metadata.query_start_loc[:-1].view(1, -1))
            & (token_rows < metadata.query_start_loc[1:].view(1, -1))
            & (sequence_rows < metadata.num_seqs)
            & (metadata.convolution_slots.view(1, -1) >= 0)
            & (token_rows < metadata.num_tokens)).any(dim=1, keepdim=True)
        gated = gated.masked_fill(~live, 0)
        normalized = normalized.masked_fill(~live, 0)
        if partitions is None:
            convolved = torch.empty_like(normalized)
            gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
                for shape, stride, dtype in self.convolution_scratch)
            short_conv_out(normalized, self.module.conv1d.weight.squeeze(1), metadata.query_start_loc,
                metadata.convolution_slots, metadata.fresh, metadata.accepted_tokens, metadata.fresh,
                metadata.num_seqs, metadata.num_tokens, self.state, convolved, gathered, request_ids,
                None, self.convolution_plan.handle)
        else:
            values = tuple(convolution(part.gather(normalized), part.metadata)
                for part, convolution in zip(partitions.parts, self.convolutions, strict=True))
            convolved = partitions.combine(values)
        return gated + convolved



class PreparedPLEConvolution:
    """Phase-specific history update after the shared PLE projections and gates."""

    def __init__(self, module, scratch, state, metadata, *, mode, session, name, workspace):
        from hyperflare_recipes.components.recurrent import prepare_sequence_binding

        caps = short_conv.Caps(device=scratch.normalized.device, mode=mode,
            channels=scratch.normalized.shape[1],
            kernel_size=4, dilation=3, max_tokens=scratch.normalized.shape[0],
            max_seqs=metadata.query_start_loc.numel() - 1, max_state_slots=state.shape[0],
            max_speculative_tokens=state.shape[2] - 9)
        args = dict(x=scratch.normalized, conv_weight=module.conv1d.weight.squeeze(1),
            query_start_loc=metadata.query_start_loc, state_slot_ids=metadata.convolution_slots,
            state_is_fresh=metadata.fresh, num_accepted_tokens=metadata.accepted_tokens,
            num_seqs=metadata.num_seqs, num_tokens=metadata.num_tokens, conv_state=state,
            out=scratch.convolved)
        plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**args))
        self.plan, self.weight, self.state = plan, args["conv_weight"], state
        self.binding = prepare_sequence_binding(plan, args, session=session, name=name,
            public_bind=short_conv.bind, mode=mode, bind_plan=True, workspace=workspace,
            set_binding=lambda binding: setattr(self, "binding", binding))

    def functional(self, *, session):
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(t.shape), tuple(t.stride()), t.dtype)
            for t in (self.binding.gathered_state, self.binding.request_ids))
        self.binding = None

    def __call__(self, source, metadata):
        output = torch.empty_like(source)
        gathered, request_ids = (torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            for shape, stride, dtype in self.scratch_layout)
        short_conv_out(source, self.weight, metadata.query_start_loc, metadata.convolution_slots,
            metadata.fresh, metadata.accepted_tokens, metadata.fresh, metadata.num_seqs,
            metadata.num_tokens, self.state, output, gathered, request_ids, None, self.plan.handle)
        return output


__all__ = [
    "LookaheadInputs",
    "PLETable",
    "PLEMetadata",
    "PLEScratch",
    "PreparedPLE",
    "allocate_convolution_state",
    "table_layout",
]

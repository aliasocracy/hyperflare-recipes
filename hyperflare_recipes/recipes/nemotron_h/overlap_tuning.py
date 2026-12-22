# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation-time overlap-vs-serial composition tuning for Nemotron-H blocks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import gc
import hashlib
import json

import torch
from b12x.preparation import PreparedCall, is_composite_plan

from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.composition_tuning import (
    PreparedComposition,
    composition_race_session,
    plan_identity,
    race_compositions,
)
from ignition.preparation.execution import GraphSignature
from ignition.preparation.persistent import active_core_storage
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

OVERLAP_SCHEDULE_SERIAL = "serial"
OVERLAP_SCHEDULE_OVERLAPPED = "overlapped"
OVERLAP_SCHEDULES = (OVERLAP_SCHEDULE_SERIAL, OVERLAP_SCHEDULE_OVERLAPPED)

MAMBA_OVERLAP_RACE_MAX_TOKENS = 64
DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS = 64
DEFAULT_OVERLAP_RTOL = 2e-2
DEFAULT_OVERLAP_ATOL = 2e-2

_OVERLAP_OPERATION = "nemotron_h.projection_overlap"
_OVERLAP_WORKLOAD_VERSION = 1


def session_autotune_enabled(session) -> bool:
    """Return whether ``session`` has preparation-time autotuning enabled."""
    if session is None:
        return False
    effort = getattr(session, "autotune_effort", None)
    if effort is not None:
        return str(effort).lower() != "off" and bool(getattr(session, "autotune", True))
    return bool(getattr(session, "autotune", False))


def is_sm121_device(device) -> bool:
    """Return whether ``device`` is a CUDA SM121 GPU."""
    resolved = torch.device(device)
    return resolved.type == "cuda" and torch.cuda.get_device_capability(resolved) == (
        12,
        1,
    )


def active_sm_count_for_device(device) -> int:
    """Return the active compute SM count for ``device`` (respecting Green Contexts)."""
    if device is None:
        return 1
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return 1
    from b12x._lib.utils.device import get_active_sm_count

    return max(1, int(get_active_sm_count(resolved)))


def default_mamba_overlap_schedule(tokens: int, device) -> str:
    """Conservative fallback schedule used when autotuning is disabled."""
    max_tokens = 16 if is_sm121_device(device) else MAMBA_OVERLAP_RACE_MAX_TOKENS
    return (
        OVERLAP_SCHEDULE_OVERLAPPED
        if int(tokens) <= max_tokens
        else OVERLAP_SCHEDULE_SERIAL
    )


def default_draft_mlp_overlap_schedule(tokens: int, device) -> str:
    """Conservative fallback schedule used when autotuning is disabled."""
    overlap = int(tokens) <= 16 or not is_sm121_device(device)
    return OVERLAP_SCHEDULE_OVERLAPPED if overlap else OVERLAP_SCHEDULE_SERIAL


def weight_format_signature(weight) -> str:
    """Return a compact, stable descriptor of a linear weight format."""
    if weight is None:
        return "none"
    if isinstance(weight, torch.Tensor):
        return f"tensor:{weight.dtype}:{tuple(weight.shape)}"
    parts = [type(weight).__name__]
    for attr in ("out_features", "in_features", "global_scale_kind", "dtype"):
        value = getattr(weight, attr, None)
        if value is not None:
            parts.append(f"{attr}={value}")
    if getattr(weight, "activation_global_scale", None) is not None:
        parts.append("static_act_scale=1")
    return ":".join(parts)


def _require_positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _normalize_signature(signature: Mapping[str, object] | str) -> str:
    if isinstance(signature, str):
        return signature
    return json.dumps(dict(signature), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class ProjectionOverlapKey:
    """Catalog-independent geometry key for coalescing overlap-vs-serial races."""

    kind: str
    rows: int
    hidden: int
    active_sms: int
    signature: str

    def to_geometry(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "rows": self.rows,
            "hidden": self.hidden,
            "active_sms": self.active_sms,
            "signature": self.signature,
        }


def make_projection_overlap_key(
    *,
    kind: str,
    rows: int,
    hidden: int,
    signature: Mapping[str, object] | str,
    device=None,
    active_sms: int | None = None,
) -> ProjectionOverlapKey:
    """Build a normalized ``ProjectionOverlapKey`` incorporating active SM count."""
    if not kind:
        raise ValueError("projection overlap key requires a non-empty kind")
    sms = active_sm_count_for_device(device) if active_sms is None else active_sms
    return ProjectionOverlapKey(
        kind=str(kind),
        rows=_require_positive_int("rows", int(rows)),
        hidden=_require_positive_int("hidden", int(hidden)),
        active_sms=_require_positive_int("active_sms", int(sms)),
        signature=_normalize_signature(signature),
    )


@dataclass(frozen=True)
class ProjectionOverlapTrial:
    """Representative trial fixture for racing serial vs overlapped projection schedules."""

    build_candidate_forward: Callable[[str], Callable[[], None]]
    plans: tuple[tuple[str, object], ...]
    output_tensor: torch.Tensor
    produce_inputs: tuple[Callable[[], None], ...]
    holdout_producers: tuple[Callable[[], None], ...] = ()
    reset_output: Callable[[], None] | None = None
    prepare_state: Callable[[], None] | None = None
    cleanup: Callable[[], None] | None = None
    resident_bytes: int = 0
    signature_kind: str = "decode"
    numerics: str = "bf16-projection-overlap-v1"
    workload: Mapping[str, object] | None = None
    benchmark_repetitions: int = 8
    rtol: float = DEFAULT_OVERLAP_RTOL
    atol: float = DEFAULT_OVERLAP_ATOL


class _SingleRankCoordinator:
    """In-process single-rank coordinator for local ``race_compositions`` calls."""

    ranks = (0,)

    @staticmethod
    def barrier(key, ranks) -> None:
        del key, ranks

    @staticmethod
    def same_on_every_rank(value) -> bool:
        del value
        return True

    def __call__(self, progress):
        if progress.ready_collective_tuning is not None:
            return (progress.ready_collective_tuning,)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None


_SINGLE_RANK_COORDINATOR = _SingleRankCoordinator()


def _identifiable_plans(
    plans: Sequence[tuple[str, object]],
) -> tuple[tuple[str, object], ...]:
    kept = []
    for role, plan in plans:
        if plan is None:
            continue
        if is_composite_plan(plan) or (
            getattr(plan, "selection", None) is not None
            and getattr(plan, "prepared", None) is not None
        ):
            kept.append((str(role), plan))
    return tuple(kept)


def collect_projection_plans(
    *role_and_projections: tuple[str, object],
    extra_plans: Sequence[tuple[str, object]] = (),
) -> tuple[tuple[str, object], ...]:
    """Collect materialized child plans from projections and auxiliary operators."""
    plans: list[tuple[str, object]] = []
    for role, projection in role_and_projections:
        if projection is None:
            continue
        multi = getattr(projection, "plans", None)
        if multi is not None:
            for idx, sub in enumerate(multi):
                if sub is not None:
                    plans.append((f"{role}.{idx}", sub))
        else:
            plan = getattr(projection, "plan", None)
            if plan is not None:
                plans.append((role, plan))
        qplan = getattr(projection, "quantizer_plan", None)
        if qplan is not None:
            plans.append((f"{role}_quantizer", qplan))
    for role, plan in extra_plans:
        if plan is not None:
            plans.append((role, plan))
    return tuple(plans)


def child_plans_digest(plans: Sequence[tuple[str, object]]) -> str:
    """Hash materialized child plan identities so heterogeneous layers never coalesce."""
    identifiable = _identifiable_plans(plans)
    if not identifiable:
        return "none"
    payload = [(role, plan_identity(plan)) for role, plan in identifiable]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]


def _validate_candidates(
    default_schedule: str, candidates: Sequence[str] | None = None
) -> tuple[str, ...]:
    chosen = OVERLAP_SCHEDULES if candidates is None else tuple(candidates)
    if not chosen or any(c not in OVERLAP_SCHEDULES for c in chosen):
        raise ValueError(f"unsupported overlap schedule candidates: {chosen!r}")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"duplicate overlap schedule candidates: {chosen!r}")
    if default_schedule not in chosen:
        raise ValueError(
            f"default overlap schedule {default_schedule!r} not in {chosen!r}"
        )
    return chosen


def _session_overlap_cache(session) -> dict[tuple[object, ...], dict[str, object]]:
    cache = getattr(session, "_nemotron_projection_overlap_cache", None)
    if cache is None:
        cache = {}
        session._nemotron_projection_overlap_cache = cache
    return cache


def _overlap_session_cache_key(
    key: ProjectionOverlapKey,
    candidates: tuple[str, ...],
    *,
    cache_policy: str,
    numerics: str,
    rtol: float,
    atol: float,
    plan_digest: str,
) -> tuple[object, ...]:
    return (
        key,
        candidates,
        str(cache_policy),
        str(numerics),
        float(rtol),
        float(atol),
        str(plan_digest),
    )


def _forward_names(
    key: ProjectionOverlapKey, candidates: tuple[str, ...], *, plan_digest: str
) -> dict[str, str]:
    sig_hash = hashlib.sha256(
        f"{key.kind}:{key.rows}:{key.hidden}:{key.active_sms}:{key.signature}:{plan_digest}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    return {
        schedule: f"overlap_{key.kind}_{key.rows}_{sig_hash}_{schedule}"
        for schedule in candidates
    }


def _overlap_signature(
    key: ProjectionOverlapKey, signature_kind: str
) -> GraphSignature:
    if signature_kind == "prefill":
        return GraphSignature("prefill", 1, key.rows, ())
    return GraphSignature("decode", key.rows, 1, ())


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm().item() / (bf.norm().item() + 1e-6))


def measure_reference_repeatability(
    samples: Sequence[torch.Tensor],
    *,
    reference_schedule: str,
    rtol: float,
    atol: float,
) -> tuple[torch.Tensor, float, float, float]:
    """Measure reference self-repeatability and enforce hard safety ceilings."""
    ref0 = samples[0]
    if not torch.isfinite(ref0).all():
        raise AssertionError(
            f"reference schedule {reference_schedule!r} produced non-finite output"
        )
    ref_scale = max(1.0, float(ref0.float().abs().max().item()))
    ref_max_jitter = max(
        (
            float((ref0.float() - sample.float()).abs().max().item())
            for sample in samples[1:]
        ),
        default=0.0,
    )
    ref_l2_jitter = max(
        (_relative_l2(ref0, sample) for sample in samples[1:]), default=0.0
    )
    ref_l2_cap = min(float(rtol), 0.02)
    ref_max_cap = max(2.0 * float(atol), float(rtol) * ref_scale)
    if ref_l2_jitter > ref_l2_cap:
        raise AssertionError(
            f"reference schedule {reference_schedule!r} self-repeatability rel_l2="
            f"{ref_l2_jitter:.6f} exceeds hard cap {ref_l2_cap:.6f}"
        )
    if ref_max_jitter > ref_max_cap:
        raise AssertionError(
            f"reference schedule {reference_schedule!r} self-repeatability max_abs="
            f"{ref_max_jitter:.6f} exceeds hard cap {ref_max_cap:.6f}"
        )
    return ref0, ref_max_jitter, ref_l2_jitter, ref_scale


def validate_overlap_output_close(
    output: torch.Tensor,
    reference_stats: tuple[torch.Tensor, float, float, float],
    *,
    rtol: float,
    atol: float,
) -> None:
    """Validate candidate output against reference repeatability with hard upper caps."""
    if not torch.isfinite(output).all():
        raise AssertionError("projection overlap candidate produced non-finite output")
    ref0, ref_max_jitter, ref_l2_jitter, ref_scale = reference_stats
    cand_atol_cap = max(2.0 * float(atol), 2.0 * float(rtol) * ref_scale)
    cand_l2_cap = max(float(rtol), 0.02)
    eff_atol = (
        float(atol)
        if ref_max_jitter == 0.0
        else min(max(float(atol), 2.0 * ref_max_jitter), cand_atol_cap)
    )
    torch.testing.assert_close(output, ref0, rtol=rtol, atol=eff_atol)
    cand_l2 = _relative_l2(output, ref0)
    max_l2 = (
        float(rtol)
        if ref_max_jitter == 0.0
        else min(max(float(rtol), 3.0 * ref_l2_jitter), cand_l2_cap)
    )
    if cand_l2 > max_l2:
        raise AssertionError(
            f"projection overlap candidate rel_l2={cand_l2:.6f} exceeds "
            f"repeatability bound {max_l2:.6f}"
        )


def make_bf16_input_patterns(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    seeds: tuple[int, ...] = (811, 812, 813),
    holdout_seeds: tuple[int, ...] = (814,),
    scale: float = 0.1,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Allocate a BF16 trial input buffer and deterministic CPU-seeded patterns."""
    source_buf = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    def _pattern(seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return (
            torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16) * scale
        ).to(device)

    bench_patterns = tuple(_pattern(seed) for seed in seeds)
    holdout_patterns = tuple(_pattern(seed) for seed in holdout_seeds)
    return source_buf, bench_patterns, holdout_patterns


def select_projection_overlap(
    *,
    key: ProjectionOverlapKey,
    default_schedule: str,
    session,
    trial: ProjectionOverlapTrial | None = None,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
    race_session=None,
    candidates: Sequence[str] | None = None,
    _precompiled: tuple[dict[str, object], dict[str, object]] | None = None,
    _plan_digest: str | None = None,
    _resident_bytes: int | None = None,
) -> dict[str, object]:
    """Select ``serial`` vs ``overlapped`` via ``race_compositions`` under cold-L2 timing."""
    schedule_candidates = _validate_candidates(default_schedule, candidates)
    if not session_autotune_enabled(session):
        return {
            "implementation": default_schedule,
            "source": "default",
            "cache_hits": 0,
            "benchmarked_candidates": 0,
            "rejected_candidates": 0,
            "coverage": {},
            "session_cache_hit": False,
        }
    if trial is None:
        raise ValueError(
            "enabled projection overlap selection requires a ProjectionOverlapTrial"
        )

    eff_plan_digest = (
        child_plans_digest(trial.plans) if _plan_digest is None else str(_plan_digest)
    )
    cache_key = _overlap_session_cache_key(
        key,
        schedule_candidates,
        cache_policy=cache_policy,
        numerics=trial.numerics,
        rtol=trial.rtol,
        atol=trial.atol,
        plan_digest=eff_plan_digest,
    )
    session_cache = _session_overlap_cache(session)
    cached = session_cache.get(cache_key)
    if cached is not None:
        assert cached["implementation"] in schedule_candidates, (
            f"cached schedule {cached['implementation']!r} not in {schedule_candidates!r}"
        )
        return {**cached, "session_cache_hit": True}

    producers = tuple(trial.produce_inputs)
    if not producers:
        raise ValueError(
            "projection overlap selection requires at least one input producer"
        )
    holdouts = tuple(trial.holdout_producers)
    device = trial.output_tensor.device
    is_cuda = device.type == "cuda"
    child_plans = _identifiable_plans(trial.plans)
    dist_coordinator = (
        None
        if (coordinator is None or coordinator is _SINGLE_RANK_COORDINATOR)
        else coordinator
    )
    race_coordinator = (
        _SINGLE_RANK_COORDINATOR if dist_coordinator is None else dist_coordinator
    )

    reset_fn = (
        partial(trial.output_tensor.fill_, float("nan"))
        if trial.reset_output is None
        else trial.reset_output
    )
    forward_names = _forward_names(
        key, schedule_candidates, plan_digest=eff_plan_digest
    )
    owns_compiled = _precompiled is None
    graphs: dict[str, object] = {} if owns_compiled else _precompiled[0]
    compiled: dict[str, object] = {} if owns_compiled else _precompiled[1]
    expected_outputs: list[tuple[torch.Tensor, float, float, float]] = []
    active_step = [0]

    def _run_producer(index: int, fn: Callable[[], None]) -> None:
        active_step[0] = index
        fn()

    wrapped_producers = tuple(
        partial(_run_producer, i, fn) for i, fn in enumerate(producers)
    )
    wrapped_holdouts = tuple(
        partial(_run_producer, len(producers) + i, fn) for i, fn in enumerate(holdouts)
    )
    clocks = (
        getattr(session, "_tuning_clocks", nullcontext)
        if race_session is None
        else nullcontext
    )
    scope = (
        composition_race_session(
            session, coordinator=race_coordinator, cache_policy=cache_policy
        )
        if race_session is None
        else nullcontext(race_session)
    )
    state_prepared = False
    try:
        if owns_compiled and trial.prepare_state is not None:
            trial.prepare_state()
            state_prepared = True
        with clocks(), scope as active_race_session:
            if owns_compiled:
                signature = _overlap_signature(key, trial.signature_kind)
                forwards = {
                    forward_names[schedule]: trial.build_candidate_forward(schedule)
                    for schedule in schedule_candidates
                }
                signatures = {name: signature for name in forwards}
                wrapped_producers[0]()
                reset_fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                trial_stream = torch.cuda.Stream(device=device) if is_cuda else None
                trial_pool = torch.cuda.graph_pool_handle() if is_cuda else None
                graphs, compiled = capture_forwards(
                    forwards,
                    signatures,
                    session=active_race_session,
                    device=device,
                    stream=trial_stream,
                    pool=trial_pool,
                    coordinator=dist_coordinator,
                    report_catalog=False,
                    cache_root=cache_root,
                    retain_forwards=True,
                    compile_options=pdl_compile_options(device) if is_cuda else None,
                )

            ref_schedule = (
                OVERLAP_SCHEDULE_SERIAL
                if OVERLAP_SCHEDULE_SERIAL in schedule_candidates
                else default_schedule
            )
            ref_forward = compiled[forward_names[ref_schedule]]
            all_producers = (*wrapped_producers, *wrapped_holdouts)
            for idx, prod in enumerate(all_producers):
                samples = []
                repeat = 2
                for sample_idx in range(repeat):
                    prod()
                    reset_fn()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    if dist_coordinator is not None:
                        dist_coordinator.barrier(
                            f"projection overlap reference {key.kind}.{idx}.{sample_idx}",
                            dist_coordinator.ranks,
                        )
                    ref_forward()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    samples.append(trial.output_tensor.clone())
                expected_outputs.append(
                    measure_reference_repeatability(
                        samples,
                        reference_schedule=ref_schedule,
                        rtol=trial.rtol,
                        atol=trial.atol,
                    )
                )

            def validate_fn() -> None:
                validate_overlap_output_close(
                    trial.output_tensor,
                    expected_outputs[active_step[0]],
                    rtol=trial.rtol,
                    atol=trial.atol,
                )

            # Pass owners=() so the b12x race session never retains trial buffers across races;
            # the trial lifetime spans the full race_compositions call and cleans up below.
            prepared_candidates = {}
            for schedule in schedule_candidates:
                forward = compiled[forward_names[schedule]]
                call = PreparedCall(
                    run=forward,
                    output=trial.output_tensor,
                    produce=wrapped_producers[0],
                    benchmark_producers=wrapped_producers,
                    reset=reset_fn,
                    validate=validate_fn,
                    owners=(),
                    capture_safe=True,
                    benchmark_repetitions=trial.benchmark_repetitions,
                )
                prepared_candidates[schedule] = PreparedComposition(
                    forward, child_plans, call
                )

            race_workload = (
                dict(trial.workload)
                if trial.workload is not None
                else {
                    "version": _OVERLAP_WORKLOAD_VERSION,
                    "rows": key.rows,
                    "patterns": len(producers),
                }
            )
            race_workload.setdefault("candidates", list(schedule_candidates))
            resident = (
                int(trial.resident_bytes)
                if _resident_bytes is None
                else int(_resident_bytes)
            )
            chosen = race_compositions(
                prepared_candidates,
                operation=_OVERLAP_OPERATION,
                geometry=key.to_geometry(),
                numerics=trial.numerics,
                workload=race_workload,
                default=default_schedule,
                session=session,
                coordinator=race_coordinator,
                cache_policy=cache_policy,
                resident_bytes=resident,
                race_session=active_race_session,
            )
            if dist_coordinator is not None and hasattr(
                dist_coordinator, "same_on_every_rank"
            ):
                if not dist_coordinator.same_on_every_rank(chosen["implementation"]):
                    raise RuntimeError(
                        "ranks selected different projection overlap schedules"
                    )
            winner_forward = compiled[forward_names[chosen["implementation"]]]
            for idx, holdout_prod in enumerate(wrapped_holdouts):
                holdout_prod()
                reset_fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                if dist_coordinator is not None:
                    dist_coordinator.barrier(
                        f"projection overlap holdout {key.kind}.{idx}",
                        dist_coordinator.ranks,
                    )
                winner_forward()
                if is_cuda:
                    torch.cuda.synchronize(device)
                validate_fn()
    finally:
        if owns_compiled:
            if graphs:
                reset_captured_graphs(graphs, drain_device=device if is_cuda else None)
            for forward in compiled.values():
                forward.retire_after_capture()
            if state_prepared and trial.cleanup is not None:
                trial.cleanup()
        expected_outputs.clear()

    record = dict(chosen)
    session_cache[cache_key] = record
    return {**record, "session_cache_hit": False}


_OVERLAP_TUNING_BATCH_BYTES = 256 << 20


@dataclass
class _OverlapTargetEntry:
    key: ProjectionOverlapKey
    default_schedule: str
    make_trial: Callable[[], ProjectionOverlapTrial]
    apply_schedule: Callable[[str], None]
    plan_signature: Callable[[], str] | None = None
    numerics: str | None = None
    rtol: float = DEFAULT_OVERLAP_RTOL
    atol: float = DEFAULT_OVERLAP_ATOL
    estimated_trial_bytes: int | None = None


def _estimate_group_trial_bytes(
    key: ProjectionOverlapKey, entry: _OverlapTargetEntry
) -> int:
    if entry.estimated_trial_bytes is not None:
        return max(1, int(entry.estimated_trial_bytes))
    return max(1, int(key.rows) * int(key.hidden) * 12)


def _batch_overlap_groups(
    items: list[tuple[int, ProjectionOverlapKey, str, list[_OverlapTargetEntry]]],
    *,
    budget_bytes: int = _OVERLAP_TUNING_BATCH_BYTES,
) -> list[list[tuple[int, ProjectionOverlapKey, str, list[_OverlapTargetEntry]]]]:
    """Partition cache-miss overlap groups into deterministic memory-bounded capture batches."""
    limit = max(1, int(budget_bytes))
    batches: list[
        list[tuple[int, ProjectionOverlapKey, str, list[_OverlapTargetEntry]]]
    ] = []
    current: list[tuple[int, ProjectionOverlapKey, str, list[_OverlapTargetEntry]]] = []
    used = 0
    for item in items:
        _, key, _, entries = item
        size = _estimate_group_trial_bytes(key, entries[0])
        if current and used + size > limit:
            batches.append(current)
            current, used = [], 0
        current.append(item)
        used += size
    if current:
        batches.append(current)
    return batches


def _static_session_cache_key(
    key: ProjectionOverlapKey,
    plan_sig: str,
    entry: _OverlapTargetEntry,
    schedule_candidates: tuple[str, ...],
    *,
    cache_policy: str,
) -> tuple[object, ...] | None:
    if entry.numerics is None or entry.plan_signature is None:
        return None
    return _overlap_session_cache_key(
        key,
        schedule_candidates,
        cache_policy=cache_policy,
        numerics=entry.numerics,
        rtol=entry.rtol,
        atol=entry.atol,
        plan_digest=plan_sig,
    )


class ProjectionOverlapTuning:
    """Coalesce Nemotron-H overlap targets by geometry and child plans, race once, and bind."""

    def __init__(self) -> None:
        self._entries: list[_OverlapTargetEntry] = []
        self._total_callbacks: int = 0
        self._seen_callbacks: int = 0
        self._report: list[dict[str, object]] = []

    def __bool__(self) -> bool:
        return bool(self._entries)

    @property
    def report(self) -> list[dict[str, object]]:
        return list(self._report)

    def register(
        self,
        *,
        key: ProjectionOverlapKey,
        default_schedule: str,
        make_trial: Callable[[], ProjectionOverlapTrial],
        apply_schedule: Callable[[str], None],
        plan_signature: Callable[[], str] | None = None,
        numerics: str | None = None,
        rtol: float = DEFAULT_OVERLAP_RTOL,
        atol: float = DEFAULT_OVERLAP_ATOL,
        estimated_trial_bytes: int | None = None,
    ) -> _OverlapTargetEntry:
        _validate_candidates(default_schedule, None)
        entry = _OverlapTargetEntry(
            key=key,
            default_schedule=default_schedule,
            make_trial=make_trial,
            apply_schedule=apply_schedule,
            plan_signature=plan_signature,
            numerics=numerics,
            rtol=float(rtol),
            atol=float(atol),
            estimated_trial_bytes=estimated_trial_bytes,
        )
        self._entries.append(entry)
        return entry

    def schedule_callback(self, session, *, workspace=None) -> None:
        """Schedule a counted finalizer so tuning executes once after every binding finalizes."""

        def _on_finalized() -> None:
            self._seen_callbacks += 1
            if self._seen_callbacks == self._total_callbacks and self._entries:
                self.tune(session, coordinator=getattr(session, "_coordinator", None))

        if isinstance(session, RecordedPreparationSession):
            self._total_callbacks += 1
            session.register_finalizer(_on_finalized)
        elif isinstance(workspace, ScratchArena):
            self._total_callbacks += 1
            workspace.register_finalizer(_on_finalized)
        else:
            raise TypeError(
                "projection overlap scheduling requires RecordedPreparationSession or ScratchArena"
            )

    def _grouped_entries(
        self,
    ) -> list[tuple[ProjectionOverlapKey, str, list[_OverlapTargetEntry]]]:
        groups: dict[tuple[ProjectionOverlapKey, str], list[_OverlapTargetEntry]] = {}
        for entry in self._entries:
            plan_sig = (
                "" if entry.plan_signature is None else str(entry.plan_signature())
            )
            bucket_key = (entry.key, plan_sig)
            bucket = groups.get(bucket_key)
            if bucket is None:
                groups[bucket_key] = [entry]
            else:
                if bucket[0].default_schedule != entry.default_schedule:
                    raise ValueError(
                        f"conflicting default overlap schedules for {entry.key}: "
                        f"{bucket[0].default_schedule!r} vs {entry.default_schedule!r}"
                    )
                bucket.append(entry)
        return [
            (static_key, plan_sig, entries)
            for (static_key, plan_sig), entries in groups.items()
        ]

    def tune(
        self,
        session,
        *,
        coordinator=None,
        cache_policy: str = "cold",
        cache_root=None,
        batch_budget_bytes: int = _OVERLAP_TUNING_BATCH_BYTES,
    ) -> list[dict[str, object]]:
        if not self._entries:
            return []
        grouped = self._grouped_entries()
        self._entries.clear()

        replica = getattr(session, "tuning_replica", None)
        skip_replica = replica is not None and getattr(replica, "index", 0) != 0
        if not session_autotune_enabled(session) or skip_replica:
            report = []
            for key, _plan_sig, entries in grouped:
                default_schedule = entries[0].default_schedule
                for entry in entries:
                    entry.apply_schedule(default_schedule)
                report.append(
                    {
                        "geometry": key.to_geometry(),
                        "targets": len(entries),
                        "implementation": default_schedule,
                        "source": "default",
                        "cache_hits": 0,
                        "benchmarked_candidates": 0,
                        "rejected_candidates": 0,
                        "coverage": {},
                        "session_cache_hit": False,
                    }
                )
            self._report.extend(report)
            return report

        dist_coordinator = (
            None
            if (coordinator is None or coordinator is _SINGLE_RANK_COORDINATOR)
            else coordinator
        )
        race_coordinator = (
            _SINGLE_RANK_COORDINATOR if dist_coordinator is None else dist_coordinator
        )
        session_cache = _session_overlap_cache(session)

        ordered_report: list[dict[str, object] | None] = [None] * len(grouped)
        miss_items: list[
            tuple[int, ProjectionOverlapKey, str, list[_OverlapTargetEntry]]
        ] = []
        for idx, (key, plan_sig, entries) in enumerate(grouped):
            rep = entries[0]
            schedule_candidates = _validate_candidates(rep.default_schedule, None)
            pre_cache_key = _static_session_cache_key(
                key,
                plan_sig,
                rep,
                schedule_candidates,
                cache_policy=cache_policy,
            )
            if pre_cache_key is not None and pre_cache_key in session_cache:
                chosen = {**session_cache[pre_cache_key], "session_cache_hit": True}
                for entry in entries:
                    entry.apply_schedule(str(chosen["implementation"]))
                ordered_report[idx] = {
                    "geometry": key.to_geometry(),
                    "targets": len(entries),
                    **chosen,
                }
            else:
                miss_items.append((idx, key, plan_sig, entries))

        if miss_items:
            storage = active_core_storage()
            mem_scope = (
                nullcontext()
                if storage is None
                else storage.transient(
                    allow_pinned=not getattr(storage, "_retention_scope", False)
                )
            )
            clocks = getattr(session, "_tuning_clocks", nullcontext)
            batches = _batch_overlap_groups(miss_items, budget_bytes=batch_budget_bytes)
            with (
                mem_scope,
                clocks(),
                composition_race_session(
                    session, coordinator=race_coordinator, cache_policy=cache_policy
                ) as race_session,
            ):
                for batch in batches:
                    prepared_groups: list[
                        tuple[
                            int,
                            ProjectionOverlapKey,
                            list[_OverlapTargetEntry],
                            ProjectionOverlapTrial | None,
                            dict[str, str],
                            str,
                            tuple[object, ...],
                            tuple[str, ...],
                        ]
                    ] = []
                    by_device_forwards: dict[
                        torch.device, dict[str, Callable[[], None]]
                    ] = {}
                    by_device_signatures: dict[
                        torch.device, dict[str, GraphSignature]
                    ] = {}
                    by_device_resident_bytes: dict[torch.device, int] = {}
                    captured_by_device: dict[
                        torch.device, tuple[dict[str, object], dict[str, object]]
                    ] = {}
                    prepared_trials: list[ProjectionOverlapTrial] = []
                    try:
                        for idx, key, plan_sig, entries in batch:
                            rep = entries[0]
                            schedule_candidates = _validate_candidates(
                                rep.default_schedule, None
                            )
                            pre_cache_key = _static_session_cache_key(
                                key,
                                plan_sig,
                                rep,
                                schedule_candidates,
                                cache_policy=cache_policy,
                            )
                            if (
                                pre_cache_key is not None
                                and pre_cache_key in session_cache
                            ):
                                prepared_groups.append(
                                    (
                                        idx,
                                        key,
                                        entries,
                                        None,
                                        {},
                                        plan_sig,
                                        pre_cache_key,
                                        schedule_candidates,
                                    )
                                )
                                continue
                            trial = rep.make_trial()
                            eff_plan_digest = (
                                plan_sig
                                if plan_sig
                                else child_plans_digest(trial.plans)
                            )
                            cache_key = _overlap_session_cache_key(
                                key,
                                schedule_candidates,
                                cache_policy=cache_policy,
                                numerics=trial.numerics,
                                rtol=trial.rtol,
                                atol=trial.atol,
                                plan_digest=eff_plan_digest,
                            )
                            if cache_key in session_cache:
                                del trial
                                prepared_groups.append(
                                    (
                                        idx,
                                        key,
                                        entries,
                                        None,
                                        {},
                                        eff_plan_digest,
                                        cache_key,
                                        schedule_candidates,
                                    )
                                )
                                continue
                            if trial.prepare_state is not None:
                                trial.prepare_state()
                                prepared_trials.append(trial)
                            forward_names = _forward_names(
                                key, schedule_candidates, plan_digest=eff_plan_digest
                            )
                            signature = _overlap_signature(key, trial.signature_kind)
                            device = trial.output_tensor.device
                            is_cuda = device.type == "cuda"
                            producers = tuple(trial.produce_inputs)
                            if not producers:
                                raise ValueError(
                                    "projection overlap selection requires at least one input producer"
                                )
                            reset_fn = (
                                partial(trial.output_tensor.fill_, float("nan"))
                                if trial.reset_output is None
                                else trial.reset_output
                            )
                            producers[0]()
                            reset_fn()
                            if is_cuda:
                                torch.cuda.synchronize(device)
                            dev_forwards = by_device_forwards.setdefault(device, {})
                            dev_signatures = by_device_signatures.setdefault(device, {})
                            by_device_resident_bytes[device] = (
                                by_device_resident_bytes.get(device, 0)
                                + int(trial.resident_bytes)
                            )
                            for schedule in schedule_candidates:
                                name = forward_names[schedule]
                                dev_forwards[name] = trial.build_candidate_forward(
                                    schedule
                                )
                                dev_signatures[name] = signature
                            prepared_groups.append(
                                (
                                    idx,
                                    key,
                                    entries,
                                    trial,
                                    forward_names,
                                    eff_plan_digest,
                                    cache_key,
                                    schedule_candidates,
                                )
                            )

                        for device, dev_forwards in by_device_forwards.items():
                            is_cuda = device.type == "cuda"
                            trial_stream = (
                                torch.cuda.Stream(device=device) if is_cuda else None
                            )
                            trial_pool = (
                                torch.cuda.graph_pool_handle() if is_cuda else None
                            )
                            captured_by_device[device] = capture_forwards(
                                dev_forwards,
                                by_device_signatures[device],
                                session=race_session,
                                device=device,
                                stream=trial_stream,
                                pool=trial_pool,
                                coordinator=dist_coordinator,
                                report_catalog=False,
                                cache_root=cache_root,
                                retain_forwards=True,
                                compile_options=pdl_compile_options(device)
                                if is_cuda
                                else None,
                            )

                        for (
                            idx,
                            key,
                            entries,
                            trial,
                            forward_names,
                            eff_plan_digest,
                            cache_key,
                            schedule_candidates,
                        ) in prepared_groups:
                            rep = entries[0]
                            if trial is None:
                                cached = session_cache[cache_key]
                                chosen = {**cached, "session_cache_hit": True}
                            else:
                                dev_graphs, dev_compiled = captured_by_device[
                                    trial.output_tensor.device
                                ]
                                group_graphs = {
                                    name: dev_graphs[name]
                                    for name in forward_names.values()
                                    if name in dev_graphs
                                }
                                group_compiled = {
                                    name: dev_compiled[name]
                                    for name in forward_names.values()
                                }
                                chosen = select_projection_overlap(
                                    key=key,
                                    default_schedule=rep.default_schedule,
                                    session=session,
                                    trial=trial,
                                    coordinator=coordinator,
                                    cache_policy=cache_policy,
                                    cache_root=cache_root,
                                    race_session=race_session,
                                    candidates=schedule_candidates,
                                    _precompiled=(group_graphs, group_compiled),
                                    _plan_digest=eff_plan_digest,
                                    _resident_bytes=by_device_resident_bytes[
                                        trial.output_tensor.device
                                    ],
                                )
                            for entry in entries:
                                entry.apply_schedule(str(chosen["implementation"]))
                            ordered_report[idx] = {
                                "geometry": key.to_geometry(),
                                "targets": len(entries),
                                **chosen,
                            }
                    finally:
                        used_cuda = any(
                            device.type == "cuda" for device in by_device_forwards
                        ) or any(device.type == "cuda" for device in captured_by_device)
                        for device, (
                            dev_graphs,
                            dev_compiled,
                        ) in captured_by_device.items():
                            if dev_graphs:
                                reset_captured_graphs(
                                    dev_graphs,
                                    drain_device=device
                                    if device.type == "cuda"
                                    else None,
                                )
                            for forward in dev_compiled.values():
                                forward.retire_after_capture()
                        captured_by_device.clear()
                        by_device_forwards.clear()
                        by_device_signatures.clear()
                        for trial in reversed(prepared_trials):
                            if trial.cleanup is not None:
                                trial.cleanup()
                        prepared_trials.clear()
                        prepared_groups.clear()
                        gc.collect()
                        if used_cuda:
                            torch.cuda.empty_cache()

        report = [item for item in ordered_report if item is not None]
        self._report.extend(report)
        return report


def _session_overlap_registry(
    session, *, create: bool
) -> ProjectionOverlapTuning | None:
    if session is None:
        return None
    registry = getattr(session, "_nemotron_projection_overlap_tuning", None)
    if registry is not None or not create:
        return registry
    registry = ProjectionOverlapTuning()
    session._nemotron_projection_overlap_tuning = registry
    return registry


def register_projection_overlap_target(
    session,
    *,
    key: ProjectionOverlapKey,
    default_schedule: str,
    make_trial: Callable[[], ProjectionOverlapTrial],
    apply_schedule: Callable[[str], None],
    plan_signature: Callable[[], str] | None = None,
    numerics: str | None = None,
    rtol: float = DEFAULT_OVERLAP_RTOL,
    atol: float = DEFAULT_OVERLAP_ATOL,
    estimated_trial_bytes: int | None = None,
    workspace=None,
) -> _OverlapTargetEntry | None:
    """Register a Nemotron-H block for preparation-time overlap racing when autotuning is enabled."""
    _validate_candidates(default_schedule, None)
    if not session_autotune_enabled(session):
        return None
    registry = _session_overlap_registry(session, create=True)
    entry = registry.register(
        key=key,
        default_schedule=default_schedule,
        make_trial=make_trial,
        apply_schedule=apply_schedule,
        plan_signature=plan_signature,
        numerics=numerics,
        rtol=rtol,
        atol=atol,
        estimated_trial_bytes=estimated_trial_bytes,
    )
    registry.schedule_callback(session, workspace=workspace)
    return entry


def mark_projection_overlap_functional(session, handle, *, workspace=None) -> None:
    """Schedule a post-functional callback so racing runs after functional finalization."""
    if handle is None or not session_autotune_enabled(session):
        return
    registry = _session_overlap_registry(session, create=False)
    if registry is not None:
        registry.schedule_callback(session, workspace=workspace)


def _tune_projection_overlaps(
    session,
    *,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
) -> list[dict[str, object]]:
    """Explicitly run and bind all queued projection overlap races on ``session``."""
    registry = _session_overlap_registry(session, create=False)
    if registry is None or not registry:
        return []
    return registry.tune(
        session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        cache_root=cache_root,
    )


def _projection_overlap_report(session) -> list[dict[str, object]]:
    """Return the recorded overlap-tuning selections for ``session``."""
    registry = _session_overlap_registry(session, create=False)
    return [] if registry is None else registry.report

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for preparation-time ConcurrentSharedExpert schedule tuning."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import FrozenMapping

from hyperflare_recipes.components import expert_overlap
from hyperflare_recipes.components.expert_overlap import (
    ALL_SHARED_EXPERT_SCHEDULES,
    BASE_SHARED_EXPERT_SCHEDULES,
    SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
    SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
    SHARED_EXPERT_SCHEDULE_SERIAL,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE,
    SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE,
    ConcurrentSharedExpert,
    active_sm_count_for_device,
    candidate_shared_expert_schedules,
    default_shared_expert_schedule,
    has_shared_expert_schedule_targets,
    make_shared_expert_schedule_key,
    schedule_launch_order,
    select_shared_expert_schedule,
    session_autotune_enabled,
    tune_shared_expert_schedules,
)
from ignition.preparation.scratch import ScratchArena


class _FakePlan:
    def __init__(self, name: str):
        self.name = name
        self.selection = SimpleNamespace(
            query=FrozenMapping({"name": name}),
            config=FrozenMapping({"impl": "k0"}),
        )
        self.prepared = SimpleNamespace(programs=())
        self.contract = SimpleNamespace(
            query_schema_version=1,
            config_schema_version=1,
            semantic_version=1,
            candidate_contract_version=1,
            config_payload=lambda cfg: cfg,
        )
        self.invocation = FrozenMapping({"name": name})
        self.component_id = f"test.{name}"


def _install_fake_race_harness(
    monkeypatch,
    *,
    winner: str | dict[int, str],
    corrupt_schedule: str | None = None,
):
    """Stub capture_forwards, reset_captured_graphs, composition_race_session, and race_compositions."""
    events: dict[str, list] = {
        "capture_calls": [],
        "reset_graphs": [],
        "retired_forwards": [],
        "race_sessions": [],
        "race_calls": [],
        "validated_schedules": [],
    }

    class _FakeGraph:
        def __init__(self, name: str):
            self.name = name

    class _FakeCompiledForward:
        def __init__(self, name: str, fn):
            self.name = name
            self._fn = fn
            self.execution_identity = f"exec-id:{name}"
            self.retired = False

        def __call__(self):
            self._fn()
            if corrupt_schedule is not None and f"shared-expert-{corrupt_schedule}-" in self.name:
                # Corrupt output to prove validate() rejects divergent schedules.
                for cell in getattr(self._fn, "__closure__", None) or ():
                    val = cell.cell_contents
                    if isinstance(val, torch.Tensor) and val.ndim == 2:
                        val.add_(5.0)

        def retire_after_capture(self):
            self.retired = True
            events["retired_forwards"].append(self.name)

    def fake_capture(forwards, signatures, **kwargs):
        events["capture_calls"].append((tuple(forwards), dict(kwargs)))
        graphs = {name: _FakeGraph(name) for name in forwards}
        compiled = {name: _FakeCompiledForward(name, fn) for name, fn in forwards.items()}
        return graphs, compiled

    def fake_reset_graphs(graphs, *, drain_device=None):
        events["reset_graphs"].append((tuple(graphs), drain_device))

    def fake_race_session(session, *, coordinator, cache_policy):
        events["race_sessions"].append((session, coordinator, cache_policy))
        return nullcontext("shared-race-session")

    def fake_race(candidates, **kwargs):
        events["race_calls"].append((tuple(candidates), dict(kwargs)))
        # Verify every PreparedComposition satisfies ignition identity invariants and passes
        # NaN reset + numerical validation across its producers.
        for name, comp in candidates.items():
            identity = comp.identity()
            assert identity["forward"].startswith(f"exec-id:shared-expert-{name}-")
            call = comp.prepared_call()
            assert call.reset is not None
            assert call.validate is not None
            for produce in call.benchmark_producers:
                produce()
                call.reset()
                assert torch.isnan(call.output).all()
                call.run()
                call.validate()
                events["validated_schedules"].append(name)
        chosen = winner[len(events["race_calls"]) - 1] if isinstance(winner, dict) else winner
        return {
            "implementation": chosen,
            "source": "benchmarked",
            "cache_hits": 0,
            "benchmarked_candidates": len(candidates),
            "rejected_candidates": 0,
            "coverage": {"measured_count": len(candidates)},
        }

    monkeypatch.setattr(expert_overlap, "capture_forwards", fake_capture)
    monkeypatch.setattr(expert_overlap, "reset_captured_graphs", fake_reset_graphs)
    monkeypatch.setattr(expert_overlap, "composition_race_session", fake_race_session)
    monkeypatch.setattr(expert_overlap, "race_compositions", fake_race)
    return events


def test_schedule_candidates_launch_orders_and_defaults():
    assert candidate_shared_expert_schedules(split_down=False) == BASE_SHARED_EXPERT_SCHEDULES
    assert candidate_shared_expert_schedules(split_down=True) == ALL_SHARED_EXPERT_SCHEDULES
    assert BASE_SHARED_EXPERT_SCHEDULES == (
        "serial",
        "overlap_immediate",
        "overlap_deferred",
    )
    assert ALL_SHARED_EXPERT_SCHEDULES == (
        "serial",
        "overlap_immediate",
        "overlap_deferred",
        "split_down_pre_route",
        "split_down_post_route",
    )
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SERIAL) is None
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE) == 0
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED) == 1
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE) == 2
    assert schedule_launch_order(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE) == 2
    with pytest.raises(ValueError, match="unknown shared-expert schedule"):
        schedule_launch_order("invalid")

    assert default_shared_expert_schedule(overlap=False) == "serial"
    assert default_shared_expert_schedule(overlap=True) == "overlap_immediate"
    assert default_shared_expert_schedule(overlap=True, defer_launch=True) == "overlap_deferred"
    assert default_shared_expert_schedule(overlap=True, split_down=True) == "split_down_pre_route"
    assert (
        default_shared_expert_schedule(overlap=True, split_down=True, split_after_route=True)
        == "split_down_post_route"
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        default_shared_expert_schedule(overlap=True, defer_launch=True, split_down=True)


def test_schedule_key_normalization_and_sm_differentiation():
    assert active_sm_count_for_device(torch.device("cpu")) == 1
    assert active_sm_count_for_device(None) == 1

    key_a = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8, "modes": ["a16", "bf16"]},
        rows=8,
        active_sms=48,
    )
    key_b = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"modes": ("a16", "bf16"), "top_k": 8, "recipe": "glm53"},
        rows=8,
        active_sms=48,
    )
    assert key_a == key_b
    assert hash(key_a) == hash(key_b)
    # Geometry must be directly accepted by b12x FrozenMapping used in race_compositions.
    frozen = FrozenMapping(key_a.to_geometry())
    assert frozen["active_sms"] == 48
    assert frozen["routed_signature"]["recipe"] == "glm53"

    # Changing active_sms (40 vs 44 vs 48 SM Spark variants), rows, or split_down must differ.
    key_40 = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53-tp2", rows=8, active_sms=40
    )
    key_44 = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53-tp2", rows=8, active_sms=44
    )
    key_split = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature="glm53-tp2",
        rows=8,
        active_sms=44,
        split_down=True,
    )
    assert len({key_40, key_44, key_split}) == 3

    with pytest.raises(ValueError, match="positive integer"):
        make_shared_expert_schedule_key(
            hidden=0, sh_intermediate=1024, routed_signature="x", rows=1, active_sms=48
        )
    with pytest.raises(ValueError, match="non-empty"):
        make_shared_expert_schedule_key(
            hidden=4096, sh_intermediate=1024, routed_signature={}, rows=1, active_sms=48
        )


def test_concurrent_shared_expert_set_schedule_override_and_flags_split_down(monkeypatch):
    owner = ConcurrentSharedExpert.__new__(ConcurrentSharedExpert)
    owner.outputs = [torch.zeros((2, 8)), torch.zeros((2, 4)), torch.zeros((2, 8))]
    owner.weights = [torch.zeros((8, 8)), torch.zeros((8, 4))]
    owner.scales = [None, None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.workspace = torch.zeros(16, dtype=torch.uint8)
    owner.plans = [1, 2, 3]
    owner.activation = "swiglu"
    owner.limit = float("inf")
    owner.round_silu = True
    owner.stream_handle = 7
    owner.bound_encoded = []
    owner.encoding_offsets = [0, 0, 0]
    owner.quantizers = [0, 0]
    owner.flag_tensors = []
    owner.flag_indices = []
    owner.mlp = SimpleNamespace(down_projection=SimpleNamespace(output=owner.outputs[2]))

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED)
    assert owner.launch_order == 1 and owner.defer_launch is True
    assert owner.schedule == SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE)
    assert owner.launch_order == 2 and owner.defer_launch is False
    assert owner.schedule == SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE

    owner.set_schedule(SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    assert owner.launch_order == 0 and owner.defer_launch is False

    with pytest.raises(ValueError, match="overlap schedule"):
        owner.set_schedule(SHARED_EXPERT_SCHEDULE_SERIAL)

    observed_orders: list[tuple[str, int]] = []
    monkeypatch.setattr(
        expert_overlap,
        "_start_shared_expert",
        lambda *args: observed_orders.append(("start", args[13])),
    )
    monkeypatch.setattr(
        expert_overlap,
        "_join_shared_expert",
        lambda *args: observed_orders.append(("join", args[14])),
    )
    monkeypatch.setattr(expert_overlap, "order_barrier", lambda anchor, deps: None)

    src = torch.zeros((2, 8))
    owner.start(src, launch_order=2)
    owner.finish(src, src, launch_order=2)
    assert observed_orders == [("start", 2), ("join", 2)]
    # Explicit launch_order override must not mutate the bound schedule.
    assert owner.launch_order == 0

    # Verify _start_shared_expert_flags / _join_shared_expert_flags honor launch_order == 2 phases.
    flag_phases: list[tuple[str, int]] = []

    class _FakeStream:
        def __init__(self, *args, **kwargs):
            pass

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeStream)
    monkeypatch.setattr(
        expert_overlap,
        "_run_shared_expert",
        lambda *args, phase=0, **kwargs: flag_phases.append(("run", phase)),
    )
    expert_overlap._start_shared_expert_flags(
        src,
        owner.weights,
        owner.scales,
        owner.gains,
        owner.activation_scales,
        owner.scale_kinds,
        owner.outputs,
        owner.workspace,
        [torch.zeros(1, dtype=torch.int32)],
        [0, -1],
        owner.plans,
        owner.activation,
        owner.limit,
        owner.round_silu,
        7,
        2,
        [],
        owner.encoding_offsets,
        owner.quantizers,
        [],
    )
    expert_overlap._join_shared_expert_flags(
        src,
        src,
        owner.weights,
        owner.scales,
        owner.gains,
        owner.activation_scales,
        owner.scale_kinds,
        owner.outputs,
        owner.workspace,
        [torch.zeros(1, dtype=torch.int32)],
        [0, -1],
        owner.plans,
        owner.activation,
        owner.limit,
        owner.round_silu,
        7,
        2,
        [],
        owner.encoding_offsets,
        owner.quantizers,
    )
    assert flag_phases == [("run", 1), ("run", 2)]


@pytest.mark.parametrize(
    "session",
    [
        None,
        SimpleNamespace(autotune=False),
        SimpleNamespace(autotune=True, autotune_effort="off"),
        SimpleNamespace(autotune=False, autotune_effort="default"),
    ],
)
def test_select_shared_expert_schedule_autotune_off_zero_overhead(monkeypatch, session):
    assert session_autotune_enabled(session) is False
    monkeypatch.setattr(
        expert_overlap,
        "capture_forwards",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("capture must not run")),
    )
    monkeypatch.setattr(
        expert_overlap,
        "race_compositions",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("race must not run")),
    )
    build_calls = []
    key = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53", rows=4, active_sms=48
    )
    result = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
        session=session,
        build_candidate_forward=lambda name: build_calls.append(name),
    )
    assert result["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    assert result["source"] == "default"
    assert result["benchmarked_candidates"] == 0
    assert result["session_cache_hit"] is False
    assert build_calls == []


@pytest.mark.parametrize("split_down", [False, True])
def test_select_shared_expert_schedule_races_caches_and_cleans_up(monkeypatch, split_down):
    expected_winner = (
        SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_POST_ROUTE
        if split_down
        else SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED
    )
    events = _install_fake_race_harness(monkeypatch, winner=expected_winner)
    session = SimpleNamespace(autotune=True, autotune_effort="default")
    source_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    output_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    patterns = [torch.full((4, 8), float(i + 1), dtype=torch.bfloat16) for i in range(4)]
    producers = tuple((lambda p=p: source_buf.copy_(p)) for p in patterns[:3])
    holdouts = (lambda: source_buf.copy_(patterns[3]),)

    executed: list[str] = []

    def build_forward(schedule: str):
        def _run():
            executed.append(schedule)
            output_buf.copy_(source_buf * 2.0)

        return _run

    key = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8},
        rows=4,
        active_sms=44,
        split_down=split_down,
    )
    plans = (("router", _FakePlan("router")), ("experts", _FakePlan("experts")), ("ignored", object()))
    first = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=build_forward,
        plans=plans,
        output_tensor=output_buf,
        produce_inputs=producers,
        holdout_producers=holdouts,
    )
    expected_candidates = candidate_shared_expert_schedules(split_down=split_down)
    assert first["implementation"] == expected_winner
    assert first["source"] == "benchmarked"
    assert first["session_cache_hit"] is False
    captured_names = events["capture_calls"][0][0]
    assert len(captured_names) == len(expected_candidates)
    for cname, sched in zip(captured_names, expected_candidates, strict=True):
        assert cname.startswith(f"shared-expert-{sched}-4-")
    assert events["race_calls"][0][0] == expected_candidates
    race_kwargs = events["race_calls"][0][1]
    assert race_kwargs["operation"] == "shared-expert-overlap-schedule"
    assert race_kwargs["geometry"]["active_sms"] == 44
    assert race_kwargs["geometry"]["split_down"] is split_down
    assert race_kwargs["default"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    # Graphs and compiled forwards are always cleaned up after racing.
    assert len(events["reset_graphs"]) == 1
    assert len(events["retired_forwards"]) == len(expected_candidates)
    # Holdout pattern ran on winning schedule.
    assert executed[-1] == expected_winner
    assert torch.equal(output_buf, patterns[3] * 2.0)

    # Second call with identical key hits the session cache without recapturing or reracing.
    second = select_shared_expert_schedule(
        key=key,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=lambda name: (_ for _ in ()).throw(AssertionError("cache hit expected")),
        output_tensor=output_buf,
        produce_inputs=producers,
    )
    assert second["implementation"] == expected_winner
    assert second["session_cache_hit"] is True
    assert len(events["race_calls"]) == 1

    # Different active_sms misses the session cache and triggers a fresh race.
    key_48 = make_shared_expert_schedule_key(
        hidden=4096,
        sh_intermediate=1024,
        routed_signature={"recipe": "glm53", "top_k": 8},
        rows=4,
        active_sms=48,
        split_down=split_down,
    )
    third = select_shared_expert_schedule(
        key=key_48,
        default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        session=session,
        build_candidate_forward=build_forward,
        plans=plans,
        output_tensor=output_buf,
        produce_inputs=producers,
    )
    assert third["session_cache_hit"] is False
    assert len(events["race_calls"]) == 2
    # Different active_sms must use distinct ForwardCache names to avoid cache collisions.
    assert set(events["capture_calls"][0][0]).isdisjoint(set(events["capture_calls"][1][0]))


def test_select_shared_expert_schedule_rejects_bad_candidate_and_rank_disagreement(monkeypatch):
    source_buf = torch.ones((4, 8), dtype=torch.bfloat16)
    output_buf = torch.empty((4, 8), dtype=torch.bfloat16)
    key = make_shared_expert_schedule_key(
        hidden=4096, sh_intermediate=1024, routed_signature="glm53", rows=4, active_sms=48
    )

    # (a) split_down schedule rejected when key.split_down=False.
    with pytest.raises(ValueError, match="split_down=True"):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_SERIAL,
            session=SimpleNamespace(autotune=False),
            candidates=(SHARED_EXPERT_SCHEDULE_SERIAL, SHARED_EXPERT_SCHEDULE_SPLIT_DOWN_PRE_ROUTE),
        )

    # (b) Divergent candidate fails numerical validation and still cleans up graphs/forwards.
    events = _install_fake_race_harness(
        monkeypatch,
        winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
        corrupt_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED,
    )
    with pytest.raises(AssertionError):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=SimpleNamespace(autotune=True),
            build_candidate_forward=lambda _sched: (lambda: output_buf.copy_(source_buf)),
            output_tensor=output_buf,
            produce_inputs=(lambda: source_buf.fill_(1.0),),
        )
    assert len(events["reset_graphs"]) == 1
    assert len(events["retired_forwards"]) == len(BASE_SHARED_EXPERT_SCHEDULES)

    # (c) Multi-rank schedule disagreement raises RuntimeError and cleans up.
    events2 = _install_fake_race_harness(
        monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    )
    disagreeing_coord = SimpleNamespace(
        ranks=(0, 1),
        barrier=lambda key, ranks: None,
        same_on_every_rank=lambda value: False,
    )
    with pytest.raises(RuntimeError, match="different shared-expert overlap schedules"):
        select_shared_expert_schedule(
            key=key,
            default_schedule=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE,
            session=SimpleNamespace(autotune=True),
            build_candidate_forward=lambda _sched: (lambda: output_buf.copy_(source_buf)),
            output_tensor=output_buf,
            produce_inputs=(lambda: source_buf.fill_(1.0),),
            coordinator=disagreeing_coord,
        )
    assert len(events2["reset_graphs"]) == 1
    assert len(events2["retired_forwards"]) == len(BASE_SHARED_EXPERT_SCHEDULES)


def test_glm53_moe_schedule_registration_dedup_and_binding(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import moe

    launches: list[tuple[str, int | None]] = []

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            launches.append((self.name, None))
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        @property
        def defer_launch(self):
            return self._defer_launch

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("fork", active))
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("join", active))
            return self.mlp.out

    def _make_glm(rows: int, *, session, overlap: bool):
        routed = torch.full((rows, 4096), 2.0, dtype=torch.bfloat16)
        shared = torch.full((rows, 4096), 3.0, dtype=torch.bfloat16)
        monkeypatch.setattr(
            moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((rows, 288)))
        )
        monkeypatch.setattr(
            moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None))
        )
        monkeypatch.setattr(moe, "PreparedMLP", lambda *a, **k: _FakeMLP("shared", shared))
        monkeypatch.setattr(moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", routed))
        monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)
        gate = SimpleNamespace(
            num_group=1,
            topk_group=1,
            top_k=8,
            num_experts=288,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
        weights = SimpleNamespace(
            router=torch.zeros((288, 4096), dtype=torch.bfloat16),
            correction=torch.zeros(288),
            shared=None,
            experts_a4_prefill=False,
            experts=SimpleNamespace(num_experts=288, hidden_size=4096, intermediate_size=1024),
        )
        source = torch.zeros((rows, 4096), dtype=torch.bfloat16)
        return moe.PreparedGlmMoe(
            SimpleNamespace(gate=gate, config=SimpleNamespace(swiglu_limit=None)),
            source,
            weights,
            moe.MoeScratch.allocate(rows, 2, "cpu"),
            session=session,
            name="moe",
            workspace=ScratchArena("cpu", overlap=overlap),
        )

    # 1. --autotune-effort off: zero registrations, exact conservative defaults.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    glm_r1_off = _make_glm(1, session=off_session, overlap=True)
    glm_r4_off = _make_glm(4, session=off_session, overlap=True)
    assert has_shared_expert_schedule_targets(off_session) is False
    assert glm_r1_off.concurrent_shared.launch_order == 1
    assert glm_r4_off.concurrent_shared.launch_order == 0
    assert tune_shared_expert_schedules(off_session) == []

    # 2. workspace.overlap=False even with autotune=True: never registers.
    no_ov_session = SimpleNamespace(autotune=True, autotune_effort="default")
    glm_no_ov = _make_glm(4, session=no_ov_session, overlap=False)
    assert has_shared_expert_schedule_targets(no_ov_session) is False
    assert glm_no_ov.concurrent_shared is None

    # 3. autotune=True: two identical rows=4 layers coalesce into ONE race; rows=1 gets a second race.
    events = _install_fake_race_harness(
        monkeypatch,
        winner={0: SHARED_EXPERT_SCHEDULE_SERIAL, 1: SHARED_EXPERT_SCHEDULE_OVERLAP_DEFERRED},
    )
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    layer0 = _make_glm(4, session=on_session, overlap=True)
    layer1 = _make_glm(4, session=on_session, overlap=True)
    layer_r1 = _make_glm(1, session=on_session, overlap=True)
    assert has_shared_expert_schedule_targets(on_session) is True

    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 2
    assert len(events["race_calls"]) == 2
    assert len(events["race_sessions"]) == 1  # Shared race session across both keys.
    assert report[0]["targets"] == 2 and report[0]["implementation"] == "serial"
    assert report[1]["targets"] == 1 and report[1]["implementation"] == "overlap_deferred"
    assert has_shared_expert_schedule_targets(on_session) is False

    # Both rows=4 layers bound "serial" (concurrent_shared disabled) and run serially.
    assert layer0.concurrent_shared is None and layer1.concurrent_shared is None
    launches.clear()
    out0 = layer0(torch.zeros((4, 4096), dtype=torch.bfloat16))
    assert [name for name, _ in launches] == ["router", "route", "experts", "shared"]
    assert torch.equal(out0, torch.full((4, 4096), 5.0, dtype=torch.bfloat16))

    # rows=1 layer kept overlap_deferred (launch_order=1).
    assert layer_r1.concurrent_shared is not None and layer_r1.concurrent_shared.launch_order == 1


def test_nemotron_h_moe_schedule_registration_dedup_and_binding(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_h import moe

    launches: list[tuple[str, int | None]] = []

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            launches.append((self.name, None))
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("fork", active))
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            active = self.launch_order if launch_order is None else launch_order
            launches.append(("join", active))
            return self.mlp.out

    def _make_nh(tokens: int, *, session, overlap: bool):
        hidden = 128
        latent = 64
        routed = torch.full((tokens, hidden), 2.0, dtype=torch.bfloat16)
        shared = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16)
        monkeypatch.setattr(
            moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((tokens, 16)))
        )
        monkeypatch.setattr(
            moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None))
        )
        monkeypatch.setattr(
            moe,
            "prepare_projection",
            lambda src, w, out, *, name, **k: _FakeOp(
                "down" if name.endswith(".latent_down") else "up",
                torch.zeros((tokens, latent), dtype=torch.bfloat16) if name.endswith(".latent_down") else routed,
            ),
        )
        monkeypatch.setattr(
            moe,
            "PreparedRoutedExperts",
            lambda *a, **k: _FakeOp("experts", torch.zeros((tokens, latent), dtype=torch.bfloat16)),
        )
        monkeypatch.setattr(moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP("shared", shared))
        monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

        config = SimpleNamespace(
            hidden=hidden,
            text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
            block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4},
            local_shared_intermediate=lambda shard: 64,
        )
        experts_plan = SimpleNamespace(
            activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
            source=SimpleNamespace(format=None),
        )
        weights = {
            "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
            "correction": torch.zeros(16, dtype=torch.float32),
            "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
            "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
            "experts": SimpleNamespace(plan=experts_plan),
            "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
            "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
        }
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        return moe.PreparedLatentMoE(
            weights,
            source,
            config,
            1,
            session=session,
            name="nh",
            workspace=ScratchArena("cpu", overlap=overlap),
        )

    # 1. --autotune-effort off: exact conservative defaults, zero registrations.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    nh_t4_off = _make_nh(4, session=off_session, overlap=True)
    nh_t1_off = _make_nh(1, session=off_session, overlap=True)
    assert has_shared_expert_schedule_targets(off_session) is False
    assert nh_t4_off.concurrent_shared.launch_order == 1
    assert nh_t1_off.concurrent_shared.launch_order == 0

    # 2. workspace.overlap=False: never registers.
    no_ov_session = SimpleNamespace(autotune=True, autotune_effort="default")
    nh_no_ov = _make_nh(4, session=no_ov_session, overlap=False)
    assert has_shared_expert_schedule_targets(no_ov_session) is False
    assert nh_no_ov.concurrent_shared is None

    # 3. autotune=True: two tokens=4 layers coalesce into ONE race and bind "overlap_immediate".
    events = _install_fake_race_harness(
        monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    )
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    nh0 = _make_nh(4, session=on_session, overlap=True)
    nh1 = _make_nh(4, session=on_session, overlap=True)
    # Before tuning, conservative default for tokens=4 is overlap_deferred (launch_order=1).
    assert nh0.concurrent_shared.launch_order == 1
    assert nh1.concurrent_shared.launch_order == 1

    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 1
    assert report[0]["targets"] == 2
    assert report[0]["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    assert len(events["race_calls"]) == 1
    assert nh0.concurrent_shared.launch_order == 0
    assert nh1.concurrent_shared.launch_order == 0

    # Executing with metadata runs overlap_immediate fork/join.
    launches.clear()
    meta = SimpleNamespace(live_counts=torch.tensor([4], dtype=torch.int32))
    out = nh0(torch.zeros((4, 128), dtype=torch.bfloat16), meta)
    assert launches == [
        ("fork", 0),
        ("router", None),
        ("route", None),
        ("down", None),
        ("experts", None),
        ("up", None),
        ("join", 0),
    ]
    assert torch.equal(out, torch.full((4, 128), 5.0, dtype=torch.bfloat16))


def test_nemotron_h_sm121_tokens32_conservative_off_vs_autotune_on(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_h import moe

    class _FakeOp:
        def __init__(self, name, out):
            self.name = name
            self.out = out
            self.plan = _FakePlan(name)

        def __call__(self, *args, **kwargs):
            return self.out

    class _FakeMLP(_FakeOp):
        def __init__(self, name, out):
            super().__init__(name, out)
            self.up_projection = SimpleNamespace(plan=_FakePlan(f"{name}.up"))
            self.down_projection = SimpleNamespace(plan=_FakePlan(f"{name}.down"))
            self.activation_plan = None

    class _FakeConcurrent:
        def __init__(self, mlp, *, parallel_plans, session, workspace, defer_launch=False, **kw):
            del parallel_plans, session, workspace, kw
            self.mlp = mlp
            self._defer_launch = bool(defer_launch)
            self.launch_order = int(self._defer_launch)

        def set_schedule(self, schedule: str):
            order = schedule_launch_order(schedule)
            assert order is not None
            self._defer_launch = order == 1
            self.launch_order = order

        def start(self, source, *, anchors=(), launch_order=None):
            return SimpleNamespace(source=source)

        def finish(self, pending, routed, *, launch_order=None):
            return self.mlp.out

    tokens, hidden, latent = 32, 128, 64
    routed = torch.full((tokens, hidden), 2.0, dtype=torch.bfloat16)
    shared = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16)
    monkeypatch.setattr(moe, "UnquantizedProjection", lambda *a, **k: _FakeOp("router", torch.zeros((tokens, 16))))
    monkeypatch.setattr(moe, "PreparedRouter", lambda *a, **k: _FakeOp("route", SimpleNamespace(ids=None, weights=None)))
    monkeypatch.setattr(
        moe,
        "prepare_projection",
        lambda src, w, out, *, name, **k: _FakeOp(
            "down" if name.endswith(".latent_down") else "up",
            torch.zeros((tokens, latent), dtype=torch.bfloat16) if name.endswith(".latent_down") else routed,
        ),
    )
    monkeypatch.setattr(
        moe, "PreparedRoutedExperts", lambda *a, **k: _FakeOp("experts", torch.zeros((tokens, latent), dtype=torch.bfloat16))
    )
    monkeypatch.setattr(moe, "PreparedUngatedMLP", lambda *a, **k: _FakeMLP("shared", shared))
    monkeypatch.setattr(moe, "ConcurrentSharedExpert", _FakeConcurrent)

    config = SimpleNamespace(
        hidden=hidden,
        text={"routed_scaling_factor": 1.0, "moe_latent_size": latent},
        block_config=lambda idx: {"n_routed_experts": 16, "num_experts_per_tok": 4},
        local_shared_intermediate=lambda shard: 64,
    )
    experts_plan = SimpleNamespace(
        activation=SimpleNamespace(a16_max_tokens=0, mode=SimpleNamespace(value="a16")),
        source=SimpleNamespace(format=None),
    )
    weights = {
        "router": torch.zeros((16, hidden), dtype=torch.bfloat16),
        "correction": torch.zeros(16, dtype=torch.float32),
        "latent_down": torch.zeros((latent, hidden), dtype=torch.bfloat16),
        "latent_up": torch.zeros((hidden, latent), dtype=torch.bfloat16),
        "experts": SimpleNamespace(plan=experts_plan),
        "shared_up": torch.zeros((64, hidden), dtype=torch.bfloat16),
        "shared_down": torch.zeros((hidden, 64), dtype=torch.bfloat16),
    }

    # Simulate SM121 capability check without allocating CUDA tensors.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    orig_device_type = torch.device

    class _FakeSm121Source:
        shape = (tokens, hidden)
        dtype = torch.bfloat16
        device = SimpleNamespace(type="cuda", index=0)

    monkeypatch.setattr(
        moe,
        "declaration_tensor",
        lambda ex, name, shape, dtype, dev: torch.zeros(shape, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        moe.RouterScratch,
        "allocate",
        classmethod(lambda cls, t, dev, **kw: SimpleNamespace(ids=None, weights=None)),
    )
    monkeypatch.setattr(expert_overlap, "active_sm_count_for_device", lambda dev: 44)
    monkeypatch.setattr(
        moe,
        "make_bf16_schedule_trial_buffers",
        lambda r, h, dev, **kw: expert_overlap.make_bf16_schedule_trial_buffers(r, h, orig_device_type("cpu"), **kw),
    )

    # 1. --autotune-effort off on SM121 at tokens=32 (>16): stays serial with no overlap owner.
    off_session = SimpleNamespace(autotune=False, autotune_effort="off")
    off_block = moe.PreparedLatentMoE(
        weights, _FakeSm121Source(), config, 1, session=off_session, name="nh32",
        workspace=ScratchArena("cpu", overlap=True),
    )
    assert off_block._overlap_owner is None
    assert off_block.concurrent_shared is None
    assert off_block.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_SERIAL
    assert has_shared_expert_schedule_targets(off_session) is False

    # 2. autotune=True on SM121 at tokens=32 (<=64): starts serial, races, and binds winner.
    events = _install_fake_race_harness(monkeypatch, winner=SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE)
    on_session = SimpleNamespace(autotune=True, autotune_effort="default")
    on_block = moe.PreparedLatentMoE(
        weights, _FakeSm121Source(), config, 1, session=on_session, name="nh32_on",
        workspace=ScratchArena("cpu", overlap=True),
    )
    assert on_block._overlap_owner is not None
    assert on_block.concurrent_shared is None  # Conservative default until tuned.
    assert on_block.shared_expert_schedule == SHARED_EXPERT_SCHEDULE_SERIAL
    assert has_shared_expert_schedule_targets(on_session) is True

    # Ensure trial live_counts uses CPU in this mock.
    on_block._device = orig_device_type("cpu")
    report = tune_shared_expert_schedules(on_session)
    assert len(report) == 1
    assert report[0]["geometry"]["active_sms"] == 44
    assert report[0]["implementation"] == SHARED_EXPERT_SCHEDULE_OVERLAP_IMMEDIATE
    assert len(events["race_calls"]) == 1
    assert on_block.concurrent_shared is on_block._overlap_owner
    assert on_block.concurrent_shared.launch_order == 0

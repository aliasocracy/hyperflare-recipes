# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Predictor checkpoint schema, configuration, slab layout, and external extent packer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from b12x.moe import fused_moe
from hyperflare_recipes.components.tiered_moe.ops import temporary_expert_loading
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

ALIGN_4K = 4096
DEFAULT_RING_CAPACITY = 1024
DEFAULT_COMPLETION_SLOTS = 8192
SEGMENT_TARGET_BYTES = 4 << 30  # ~4 GiB per 4 KiB-aligned external extent shard
SCALES_CACHE_VERSION = 2

DEFAULT_PREDICTOR_REPOSITORY = "local-inference-lab/hyperflare-offload-predictors"
DEFAULT_PREDICTOR_REVISION = "1ce9d152dbce94db317fa7314e11530b0d27520d"
DEFAULT_PREDICTOR_MODELS: frozenset[str] = frozenset({"glm53", "qwen38", "deepseek41"})

MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128
SHADOW_ATTN_DIM = 256

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in", "shared.e_up",
    "shared.gru_ns", "shared.gru_nu",
    "shared.gru_gz_w", "shared.gru_gz_b",
    "shared.gru_gr_w", "shared.gru_gr_b",
    "shared.gru_gc_w", "shared.gru_gc_b",
    "shared.da_nw", "shared.da_qw", "shared.da_kvw", "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)
SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a", "lora_b", "p_in_b", "e_emb", "film_g", "film_b", "q_dma_w", "q_dma_b",
)
SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g", "nv_film_b", "q_nvme_w", "q_nvme_b",
)
SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
SHADOW_LAYER_QUANT_KEYS: frozenset[str] = frozenset({"lora_a", "lora_b", "e_emb", "q_dma_w", "q_nvme_w"})
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")

ROUTER_SCORE_MODES: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def parse_hf_weights_uri(spec: str) -> tuple[str, str, str | None] | None:
    """Parse ``hf://<owner>/<repo>/<filename>[@<revision>]`` into ``(repo_id, filename, revision)``.

    Returns ``None`` for ordinary filesystem paths that do not start with ``hf://``.
    """
    if not spec.startswith("hf://"):
        return None
    rest = spec[len("hf://"):]
    revision: str | None = None
    if "@" in rest:
        rest, rev = rest.rsplit("@", 1)
        if not rev:
            raise ValueError(f"empty revision in Hugging Face predictor URI {spec!r}")
        revision = rev
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"Hugging Face predictor URI {spec!r} must have the form "
            "'hf://<owner>/<repo>/<filename>[@<revision>]'"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


def resolve_predictor_weights(
    predictor_mode: str,
    predictor_weights: str | Path | None,
    *,
    model_tag: str | None = None,
    hub_cache: Path | str | None = None,
) -> Path | None:
    """Resolve local or Hugging Face predictor weights into a local safetensors path.

    - Explicit local paths are returned as-is without network access.
    - Explicit ``hf://<owner>/<repo>/<filename>[@<revision>]`` URIs download the named
      file into ``hub_cache``.
    - When ``predictor_weights`` is omitted and ``predictor_mode == "learned"``, fetches
      ``{model_tag}/model.safetensors`` from :data:`DEFAULT_PREDICTOR_REPOSITORY` at
      :data:`DEFAULT_PREDICTOR_REVISION`.
    - When ``predictor_weights`` is omitted and ``predictor_mode`` is ``"direct"`` or
      ``"none"``, returns ``None`` without network access.
    """
    if predictor_weights is not None:
        spec_str = str(predictor_weights)
        parsed = parse_hf_weights_uri(spec_str)
        if parsed is None:
            return Path(spec_str)
        repo_id, filename, revision = parsed
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    if predictor_mode == "learned":
        if model_tag is None or model_tag not in DEFAULT_PREDICTOR_MODELS:
            raise ValueError(
                f"no published offload predictor for model {model_tag!r}; "
                "pass --offload-predictor-weights PATH"
            )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DEFAULT_PREDICTOR_REPOSITORY,
            filename=f"{model_tag}/model.safetensors",
            revision=DEFAULT_PREDICTOR_REVISION,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    return None


def quantize_rowwise_int8_packed(weight: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D matrix ``[M, K]`` (``K % 16 == 0``) into ``[M, K + 16]`` int8 with FP32 row scales.

    Bytes ``[0..K)`` hold symmetric signed int8 weights and bytes ``[K..K+4)`` hold the
    little-endian float32 scale for each row, keeping every row 16-byte aligned for ``uint4`` loads.
    """
    if weight.ndim != 2 or weight.shape[1] < 16 or (weight.shape[1] % 16) != 0:
        raise ValueError(f"rowwise INT8 packing requires 2D tensor with K % 16 == 0, got {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).contiguous()
    q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
    packed = torch.zeros((rows, cols + 16), dtype=torch.int8, device=weight.device)
    packed[:, :cols] = q
    packed[:, cols : cols + 4] = scale.view(torch.int8)
    return packed


def validate_offload_checkpoint(
    raw: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool,
) -> dict[str, int]:
    """Validate knapsack and ShadowRecurDepthAttn checkpoint keys and tensor shapes."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for horizon_key in ("predictor.k_dma", "predictor.k_nvme"):
        if horizon_key in raw and raw[horizon_key].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {horizon_key!r} must have at least 1 element")

    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    if num_layers <= 1 or num_layers > MAX_SHADOW_LAYERS:
        raise ValueError(f"ShadowRecurDepthAttn requires 2 <= num_layers <= {MAX_SHADOW_LAYERS}, got {num_layers}")
    if num_experts <= 0 or num_experts > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"ShadowRecurDepthAttn requires 1 <= num_experts <= {MAX_SUPPORTED_EXPERTS}, got {num_experts}"
        )
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn requires hidden_size to be a positive multiple of 8, got {hidden_size}")

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        preview = ", ".join(missing_shared[:5])
        suffix = f" (+{len(missing_shared) - 5} more)" if len(missing_shared) > 5 else ""
        raise ValueError(
            f"predictor checkpoint is not a valid ShadowRecurDepthAttn file; missing shared tensors: {preview}{suffix}"
        )
    allowed_keys.update(SHADOW_SHARED_KEYS)

    p_in_shape = tuple(raw["shared.p_in"].shape)
    if len(p_in_shape) != 2 or p_in_shape[1] != hidden_size:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.p_in' has shape {p_in_shape}, expected (D, {hidden_size})"
        )
    d_model = int(p_in_shape[0])
    if d_model <= 0 or d_model > 1024 or (d_model % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn d_model must be a multiple of 8 in (0, 1024], got {d_model}")

    e_up_shape = tuple(raw["shared.e_up"].shape)
    if len(e_up_shape) != 2 or e_up_shape[0] != d_model:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.e_up' has shape {e_up_shape}, expected ({d_model}, E_dim)"
        )
    e_dim = int(e_up_shape[1])
    if e_dim <= 0 or e_dim > 512 or (e_dim % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn e_dim must be a multiple of 8 in (0, 512], got {e_dim}")

    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for l in range(num_layers - 1):
        missing_req = [f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS if f"L{l}.{k}" not in raw]
        if missing_req:
            raise ValueError(
                f"predictor checkpoint missing required ShadowRecurDepthAttn layer tensors for L{l}: "
                f"{', '.join(missing_req)}"
            )
        allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{l}.meta")

        lora_a_shape = tuple(raw[f"L{l}.lora_a"].shape)
        if len(lora_a_shape) != 2 or lora_a_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'L{l}.lora_a' has shape {lora_a_shape}, expected (R_in, {hidden_size})"
            )
        r_in = int(lora_a_shape[0])
        if r_in <= 0 or r_in > 512 or (r_in % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn L{l}.lora_a rank must be a multiple of 8 in (0, 512], got {r_in}")
        _expect_shape(f"L{l}.lora_b", (d_model, r_in))
        _expect_shape(f"L{l}.p_in_b", (d_model,))
        _expect_shape(f"L{l}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{l}.film_g", (4, d_model))
        _expect_shape(f"L{l}.film_b", (4, d_model))
        _expect_shape(f"L{l}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{l}.q_dma_b", (num_experts,))

        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" in raw]
        if nvme_present and len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
            missing_nv = [f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" not in raw]
            raise ValueError(
                f"predictor checkpoint has partial NVMe horizon tensors for L{l}; missing: {', '.join(missing_nv)}"
            )
        if nvme_present:
            allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{l}.nv_film_g", (d_model,))
            _expect_shape(f"L{l}.nv_film_b", (d_model,))
            _expect_shape(f"L{l}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{l}.q_nvme_b", (num_experts,))

        meta_k = f"L{l}.meta"
        if meta_k in raw and (raw[meta_k].ndim != 1 or raw[meta_k].numel() < 6):
            raise ValueError(
                f"predictor checkpoint tensor {meta_k!r} has shape {tuple(raw[meta_k].shape)}, expected 1D with >= 6 elements"
            )

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        if el >= num_layers:
            continue
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        missing_emb = [f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS if f"{prefix}{k}" not in raw]
        if missing_emb:
            raise ValueError(f"predictor checkpoint missing Embed-Reshaper tensors: {', '.join(missing_emb)}")
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")

        fc1_shape = tuple(raw[f"{prefix}fc1_w"].shape)
        if len(fc1_shape) != 2 or fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}fc1_w' has shape {fc1_shape}, expected (R_e, {hidden_size})"
            )
        r_e = int(fc1_shape[0])
        if r_e <= 0 or r_e > 1024 or (r_e % 8) != 0:
            raise ValueError(f"Embed-Reshaper '{prefix}fc1_w' rank must be a multiple of 8 in (0, 1024], got {r_e}")
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}meta" in raw and (raw[f"{prefix}meta"].ndim != 1 or raw[f"{prefix}meta"].numel() < 3):
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}meta' has shape {tuple(raw[f'{prefix}meta'].shape)}, "
                f"expected 1D with >= 3 elements"
            )
        max_embed_r = max(max_embed_r, r_e)

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        suffix = f" (+{len(unexpected) - 5} more)" if len(unexpected) > 5 else ""
        raise ValueError(f"predictor checkpoint contains unsupported tensors: {preview}{suffix}")

    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}


@dataclass(frozen=True)
class TieredMoeConfig:
    """Model-agnostic geometry and predictor configuration for 3-tier MoE offload."""

    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    extents_dir: Path
    predictor_mode: str = "none"  # "learned", "direct", or "none"
    predictor_weights_path: Path | None = None
    s_active_decode: int = 96
    s_active_prefill: int = 128
    max_decode_tokens: int = 8
    is_sigmoid_router: bool = False
    router_score_mode: str | None = None  # "softmax", "sigmoid", or "sqrtsoftplus"
    k_dma: int = 2
    k_nvme: int = 4
    rank: int = 0
    world_size: int = 1
    ring_capacity: int = DEFAULT_RING_CAPACITY
    completion_slots: int = DEFAULT_COMPLETION_SLOTS
    max_host_pool_bytes: int = 0
    channel_name: str = "tiered_moe"
    max_bg_inflight: int = 48

    def __post_init__(self) -> None:
        if self.predictor_mode not in ("learned", "direct", "none"):
            raise ValueError(f"unsupported predictor_mode {self.predictor_mode!r}")
        if self.predictor_mode == "learned" and self.predictor_weights_path is None:
            raise ValueError("predictor_mode='learned' requires predictor_weights_path")
        if self.router_score_mode is None:
            object.__setattr__(self, "router_score_mode", "sigmoid" if self.is_sigmoid_router else "softmax")
        elif self.router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router_score_mode {self.router_score_mode!r}")
        if self.world_size <= 0 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid tensor-parallel rank/world_size: rank={self.rank}, world_size={self.world_size}")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_experts <= 0 or self.num_experts > MAX_SUPPORTED_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.s_active_decode <= 0 or self.s_active_prefill <= 0:
            raise ValueError("staging capacities must be positive")
        if self.s_active_max > 256:
            raise ValueError("staging capacity must not exceed 256")
        if self.max_decode_tokens <= 0:
            raise ValueError("max_decode_tokens must be positive")

    @property
    def router_score_code(self) -> int:
        assert self.router_score_mode is not None
        return ROUTER_SCORE_MODES[self.router_score_mode]

    @property
    def s_active_max(self) -> int:
        return max(self.s_active_decode, self.s_active_prefill)


@dataclass(frozen=True)
class _RepresentationSpec:
    """Metadata needed to reconstruct a b12x repacked representation on the shared staging buffer."""

    rep_cls: type
    quant_mode: str
    layout: Any
    val_cls: type
    field_names: tuple[str, str, str, str]  # (w1, w2, w1s, w2s) attribute names on val_cls
    has_global_scales: bool
    workspace_spec: tuple[tuple[int, ...], torch.dtype] | None
    scalar_meta: dict[str, Any]


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte geometry of one 4 KiB-aligned packed 4-tensor b12x FP4 expert slab."""

    b_w1: int
    b_w2: int
    b_w1s: int
    b_w2s: int
    slab_bytes: int
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1s_shape: tuple[int, ...]
    w2s_shape: tuple[int, ...]
    w1_dtype: torch.dtype
    w2_dtype: torch.dtype
    w1s_dtype: torch.dtype
    w2s_dtype: torch.dtype
    template_outer_plan: Any
    template_impl_plan: Any
    template_impl_type: type
    template_rep_spec: _RepresentationSpec | None = None
    template_a4_prefill_scales: bool = False


@weight_container(("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"))
@dataclass(frozen=True)
class OffloadedLayerScales:
    """Tiny resident per-expert FP32 scales kept in VRAM (~8 KiB per layer).

    Carries its MoE layer index and a private back-reference to the bound
    :class:`TieredMoeRuntime` so shared ``PreparedRoutedExperts`` dispatches
    automatically without threading offload handles through recipe layers.
    """

    _is_offloaded_layer_scales: ClassVar[bool] = True

    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    layer: int = -1

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)


def _normalize_expert_scale_cpu(
    tensor: torch.Tensor, *, num_experts: int, name: str
) -> torch.Tensor:
    """Normalize scalar/1-element or per-expert scale tensors to contiguous float32 (num_experts,)."""
    flat = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return flat.expand(num_experts).contiguous()
    if flat.numel() == num_experts:
        return flat.contiguous()
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


def _normalize_expert_scale(
    tensor: torch.Tensor, *, num_experts: int, device: torch.device, name: str
) -> torch.Tensor:
    """Normalize a layer scale tensor to a persistent contiguous float32 (num_experts,) vector."""
    flat = tensor.detach().to(device=device, dtype=torch.float32).reshape(-1)
    if flat.numel() == 1:
        return persistent_copy(flat.expand(num_experts).contiguous())
    if flat.numel() == num_experts:
        return persistent_copy(flat.contiguous())
    raise ValueError(
        f"tiered MoE {name} must have 1 or {num_experts} elements, got shape {tuple(tensor.shape)}"
    )


class TieredExpertExtentPacker:
    """Streams one MoE layer at a time into 4 KiB-aligned external extent segments.

    Reuses previously serialized segments when ``extents_manifest.json`` matches
    the layer count, expert count, and slab byte geometry.
    """

    def __init__(self, config: TieredMoeConfig) -> None:
        self.config = config
        self.extents_dir = Path(config.extents_dir)
        self.extents_dir.mkdir(parents=True, exist_ok=True)
        self.layout: ExpertSlabLayout | None = None
        self.layer_scales: list[OffloadedLayerScales] = []
        self._reuse_existing = False
        self._manifest_path = self.extents_dir / "extents_manifest.json"
        self._dir_path = self.extents_dir / "directory.bin"
        self._scales_path = self.extents_dir / "layer_scales.pt"
        self._cached_scales_cpu: list[dict[str, torch.Tensor]] | None = None
        self._scales_to_save: list[dict[str, torch.Tensor]] = []
        self._seg_paths: list[Path] = []
        self._cur_seg_file: Any = None
        self._cur_seg_idx = -1
        self._cur_seg_offset = 0
        self._dir_entries: list[tuple[int, int, int]] = []
        self._existing_dir_entries: list[tuple[int, int, int]] | None = None
        self._resident_layers: list[tuple[fused_moe.PreparedExperts, int, int]] = []
        self._finalized = False

    def _check_existing(self, layout: ExpertSlabLayout) -> bool:
        if not (self._manifest_path.exists() and self._dir_path.exists()):
            return False
        try:
            meta = json.loads(self._manifest_path.read_text())
        except Exception:
            return False
        if (
            meta.get("num_layers") != self.config.num_layers
            or meta.get("num_experts") != self.config.num_experts
            or meta.get("intermediate_size", self.config.intermediate_size) != self.config.intermediate_size
            or meta.get("rank", 0) != self.config.rank
            or meta.get("world_size", 1) != self.config.world_size
            or meta.get("slab_bytes") != layout.slab_bytes
            or meta.get("b_w1") != layout.b_w1
            or meta.get("b_w2") != layout.b_w2
            or meta.get("b_w1s") != layout.b_w1s
            or meta.get("b_w2s") != layout.b_w2s
        ):
            return False
        segs = [self.extents_dir / name for name in meta.get("segments", ())]
        if not segs or not all(p.exists() for p in segs):
            return False
        expected_dir_bytes = self.config.num_layers * self.config.num_experts * 24
        if self._dir_path.stat().st_size != expected_dir_bytes:
            return False
        if (
            self._scales_path.exists()
            and meta.get("scales_version") == SCALES_CACHE_VERSION
            and meta.get("a4_prefill_scales") is layout.template_a4_prefill_scales
        ):
            try:
                loaded = torch.load(self._scales_path, map_location="cpu", weights_only=True)
                if (
                    isinstance(loaded, dict)
                    and loaded.get("version") == SCALES_CACHE_VERSION
                    and loaded.get("a4_prefill_scales") is layout.template_a4_prefill_scales
                    and loaded.get("num_experts") == self.config.num_experts
                    and isinstance(loaded.get("layers"), list)
                    and len(loaded["layers"]) == self.config.num_layers
                ):
                    self._cached_scales_cpu = loaded["layers"]
            except Exception:
                self._cached_scales_cpu = None
        self._seg_paths = segs
        raw_dir = self._dir_path.read_bytes()
        self._existing_dir_entries = [
            (seg_idx, rel_off, nbytes)
            for seg_idx, _pad, rel_off, nbytes in struct.iter_unpack("<IIQQ", raw_dir)
        ]
        return True

    def can_reuse_cached_scales(self, layer_idx: int) -> bool:
        """Return True when segments and layer scales are already verified on disk (layer_idx >= 1)."""
        return (
            layer_idx > 0
            and self._reuse_existing
            and self._cached_scales_cpu is not None
            and self.layout is not None
        )

    def load_cached_layer(self, layer_idx: int, *, device: torch.device) -> OffloadedLayerScales:
        """Fast-path layer ingest when verified external extents and layer scales already exist."""
        if not self.can_reuse_cached_scales(layer_idx):
            raise RuntimeError(f"cached layer scales unavailable for layer {layer_idx}")
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        assert self._cached_scales_cpu is not None and self.layout is not None
        entry = self._cached_scales_cpu[layer_idx]
        num_experts = self.config.num_experts
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(entry["a1_gscale"], num_experts=num_experts, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(entry["w1_alphas"], num_experts=num_experts, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(entry["a2_gscale"], num_experts=num_experts, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(entry["w2_alphas"], num_experts=num_experts, device=device, name="w2_alphas"),
            num_experts=num_experts,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        return scales

    def load_or_ingest(
        self,
        layer_idx: int,
        load_fn: Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
    ) -> OffloadedLayerScales:
        """Reuse verified cached scales or stream-load, pack, and release one MoE layer."""
        if self.can_reuse_cached_scales(layer_idx):
            return self.load_cached_layer(layer_idx, device=device)
        with temporary_expert_loading():
            full_experts = load_fn()
        try:
            return self.ingest_layer(layer_idx, full_experts, device=device)
        finally:
            del full_experts
            torch.cuda.empty_cache()

    def _open_next_segment(self) -> None:
        if self._cur_seg_file is not None:
            self._cur_seg_file.close()
        self._cur_seg_idx += 1
        seg_path = self.extents_dir / f"seg_{self._cur_seg_idx:03d}.bin"
        self._seg_paths.append(seg_path)
        self._cur_seg_file = seg_path.open("wb")
        self._cur_seg_offset = 0

    def ingest_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts, *, device: torch.device,
    ) -> OffloadedLayerScales:
        """Extract resident scales, write packed 4 KiB-aligned slabs for one layer, and let caller free GPU weights."""
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("tiered MoE packer requires unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        rep_spec: _RepresentationSpec | None = None
        if impl.representation is not None:
            rep = impl.representation
            rep_val = getattr(rep, "value", None)
            field_names: tuple[str, str, str, str] | None = None
            for candidate in (("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"), ("w13", "w2", "w13_scale", "w2_scale")):
                if rep_val is not None and all(hasattr(rep_val, attr) for attr in candidate):
                    field_names = candidate
                    break
            if field_names is None:
                raise ValueError(
                    f"unsupported prepared expert representation {type(rep_val).__name__}; "
                    "expected 4-tensor repacked weights aliasing w1_fp4/w2_fp4/w1_blockscale/w2_blockscale"
                )
            if (
                getattr(rep_val, field_names[0]).data_ptr() != impl.w1_fp4.data_ptr()
                or getattr(rep_val, field_names[1]).data_ptr() != impl.w2_fp4.data_ptr()
                or getattr(rep_val, field_names[2]).data_ptr() != impl.w1_blockscale.data_ptr()
                or getattr(rep_val, field_names[3]).data_ptr() != impl.w2_blockscale.data_ptr()
            ):
                raise ValueError(
                    "repacked expert representation must alias w1_fp4, w2_fp4, w1_blockscale, and w2_blockscale"
                )
            has_global_scales = (
                hasattr(rep_val, "w13_global_scale")
                and hasattr(rep_val, "w2_global_scale")
                and isinstance(rep_val.w13_global_scale, torch.Tensor)
                and isinstance(rep_val.w2_global_scale, torch.Tensor)
            )
            ws = getattr(rep_val, "workspace", None)
            workspace_spec = (tuple(ws.shape), ws.dtype) if isinstance(ws, torch.Tensor) else None
            skip_fields = {*field_names, "num_experts", "w13_global_scale", "w2_global_scale", "workspace"}
            scalar_meta = {
                k: v for k, v in vars(rep_val).items()
                if k not in skip_fields and not isinstance(v, torch.Tensor)
            }
            rep_spec = _RepresentationSpec(
                rep_cls=type(rep),
                quant_mode=rep.quant_mode,
                layout=rep.layout,
                val_cls=type(rep_val),
                field_names=field_names,
                has_global_scales=has_global_scales,
                workspace_spec=workspace_spec,
                scalar_meta=scalar_meta,
            )

        w1 = impl.w1_fp4.contiguous()
        w2 = impl.w2_fp4.contiguous()
        w1s = impl.w1_blockscale.contiguous()
        w2s = impl.w2_blockscale.contiguous()
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        if self.layout is None:
            self.layout = ExpertSlabLayout(
                b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
                w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
                template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                template_rep_spec=rep_spec,
                template_a4_prefill_scales=layer_a4_prefill_scales,
            )
            self._reuse_existing = self._check_existing(self.layout)
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )

        # Persist tiny FP32 per-expert scales in VRAM (~8 KiB/layer), broadcasting shared
        # 1-element calibration scales to (num_experts,) so staged gathers index safely by expert ID.
        scales = OffloadedLayerScales(
            a1_gscale=_normalize_expert_scale(impl.a1_gscale, num_experts=E, device=device, name="a1_gscale"),
            w1_alphas=_normalize_expert_scale(impl.w1_alphas, num_experts=E, device=device, name="w1_alphas"),
            a2_gscale=_normalize_expert_scale(impl.a2_gscale, num_experts=E, device=device, name="a2_gscale"),
            w2_alphas=_normalize_expert_scale(impl.w2_alphas, num_experts=E, device=device, name="w2_alphas"),
            num_experts=prepared.num_experts,
            hidden_size=prepared.hidden_size,
            intermediate_size=prepared.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        self.layer_scales.append(scales)
        if not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append({
                "a1_gscale": scales.a1_gscale.detach().cpu(),
                "w1_alphas": scales.w1_alphas.detach().cpu(),
                "a2_gscale": scales.a2_gscale.detach().cpu(),
                "w2_alphas": scales.w2_alphas.detach().cpu(),
            })

        if not self._reuse_existing:
            if self._cur_seg_file is None or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0):
                self._open_next_segment()

            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)

            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((self._cur_seg_idx, self._cur_seg_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        return scales

    def attach_resident_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts,
    ) -> tuple[int, int]:
        """Bind one resident MoE layer to 4 KiB-aligned slab segments for strided initialization.

        Reuses and spot-verifies existing segments in ``extents_dir`` when ``extents_manifest.json``
        matches; otherwise packs the resident layer into the same 4 KiB-aligned slab format produced
        by :meth:`ingest_layer` so resident and offloaded exports share one set of slab payloads.
        """
        if layer_idx != len(self._resident_layers):
            raise ValueError(
                f"resident layers must be attached in order: expected {len(self._resident_layers)}, got {layer_idx}"
            )
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("shared slab extents require unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        w1 = impl.w1_fp4
        w2 = impl.w2_fp4
        w1s = impl.w1_blockscale
        w2s = impl.w2_blockscale
        if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
            raise ValueError(f"resident routed expert tensors at layer {layer_idx} must be contiguous for strided init")
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layer_a4_prefill_scales = bool(getattr(impl, "a4_prefill_scales", False))
        if self.layout is None:
            self.layout = ExpertSlabLayout(
                b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
                w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
                w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
                w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
                template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
                template_a4_prefill_scales=layer_a4_prefill_scales,
            )
            self._reuse_existing = self._check_existing(self.layout)
        elif (b_w1, b_w2, b_w1s, b_w2s, slab_bytes) != (
            self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes,
        ):
            raise ValueError(
                f"layer {layer_idx} slab geometry {(b_w1, b_w2, b_w1s, b_w2s, slab_bytes)} "
                f"differs from layer 0 {(self.layout.b_w1, self.layout.b_w2, self.layout.b_w1s, self.layout.b_w2s, self.layout.slab_bytes)}"
            )
        elif layer_a4_prefill_scales != self.layout.template_a4_prefill_scales:
            raise ValueError(
                f"tiered MoE layer {layer_idx} a4_prefill_scales={layer_a4_prefill_scales} "
                f"differs from layer 0 ({self.layout.template_a4_prefill_scales})"
            )

        if not self._reuse_existing or self._cached_scales_cpu is None:
            self._scales_to_save.append({
                "a1_gscale": _normalize_expert_scale_cpu(impl.a1_gscale, num_experts=E, name="a1_gscale"),
                "w1_alphas": _normalize_expert_scale_cpu(impl.w1_alphas, num_experts=E, name="w1_alphas"),
                "a2_gscale": _normalize_expert_scale_cpu(impl.a2_gscale, num_experts=E, name="a2_gscale"),
                "w2_alphas": _normalize_expert_scale_cpu(impl.w2_alphas, num_experts=E, name="w2_alphas"),
            })

        if self._reuse_existing:
            assert self._existing_dir_entries is not None
            base_idx = layer_idx * E
            seg_idx, base_offset, first_nbytes = self._existing_dir_entries[base_idx]
            if first_nbytes != slab_bytes or seg_idx >= len(self._seg_paths):
                raise ValueError(f"existing directory entry for layer {layer_idx} has incompatible slab size or segment")
            for e in range(E):
                entry_seg, entry_off, entry_len = self._existing_dir_entries[base_idx + e]
                if entry_seg != seg_idx or entry_off != base_offset + e * slab_bytes or entry_len != slab_bytes:
                    raise ValueError(
                        f"existing slab directory at layer {layer_idx} expert {e} is not contiguous in segment {seg_idx}"
                    )
            seg_path = self._seg_paths[seg_idx]
            check_experts = (0, E - 1) if E > 1 else (0,)
            with seg_path.open("rb") as sf:
                for e in check_experts:
                    sf.seek(base_offset + e * slab_bytes)
                    disk_slab = sf.read(raw_total)
                    if len(disk_slab) != raw_total:
                        raise ValueError(
                            f"existing slab segment {seg_path} truncated at layer {layer_idx} expert {e}"
                        )
                    expected = torch.empty((raw_total,), dtype=torch.uint8)
                    expected[0:b_w1].copy_(w1[e].reshape(-1).view(torch.uint8).cpu())
                    expected[b_w1 : b_w1 + b_w2].copy_(w2[e].reshape(-1).view(torch.uint8).cpu())
                    expected[b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s[e].reshape(-1).view(torch.uint8).cpu())
                    expected[b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s[e].reshape(-1).view(torch.uint8).cpu())
                    if bytes(expected.numpy()) != disk_slab:
                        raise ValueError(
                            f"existing slab segment {seg_path} does not match resident weights at "
                            f"layer {layer_idx} expert {e}; use a fresh --offload-extents-dir"
                        )
        else:
            if (
                self._cur_seg_file is None
                or (self._cur_seg_offset + E * slab_bytes > SEGMENT_TARGET_BYTES and self._cur_seg_offset > 0)
            ):
                self._open_next_segment()
            seg_idx = self._cur_seg_idx
            base_offset = self._cur_seg_offset
            w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
            w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
            w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
            w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
            packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
            packed[:, 0:b_w1].copy_(w1_cpu)
            packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
            packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
            packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)
            self._cur_seg_file.write(memoryview(packed.numpy()))
            for e in range(E):
                self._dir_entries.append((seg_idx, base_offset + e * slab_bytes, slab_bytes))
            self._cur_seg_offset += E * slab_bytes

        self._resident_layers.append((prepared, seg_idx, base_offset))
        return seg_idx, base_offset

    def build_strided_initializers(self, *, channel_name: str = "tiered_moe") -> tuple[Any, ...]:
        """Build one StridedInitializerSpec per attached resident layer referencing finalized slab files."""
        from ignition.preparation.execution import StridedFieldSpec, StridedInitializerSpec

        if not self._resident_layers:
            return ()
        _dir_path, seg_paths, layout = self.finalize()
        E = self.config.num_experts
        b_w1, b_w2, b_w1s, b_w2s = layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s
        specs: list[StridedInitializerSpec] = []
        for layer_idx, (prepared, seg_idx, base_offset) in enumerate(self._resident_layers):
            impl = prepared._impl
            w1, w2, w1s, w2s = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
            if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
                raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
            if (
                int(w1.shape[0]) != E
                or w1[0].numel() * w1.element_size() != b_w1
                or w2[0].numel() * w2.element_size() != b_w2
                or w1s[0].numel() * w1s.element_size() != b_w1s
                or w2s[0].numel() * w2s.element_size() != b_w2s
            ):
                raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")
            fields = (
                StridedFieldSpec(address=int(w1.data_ptr()), destination_stride=b_w1, source_offset=0, nbytes=b_w1),
                StridedFieldSpec(address=int(w2.data_ptr()), destination_stride=b_w2, source_offset=b_w1, nbytes=b_w2),
                StridedFieldSpec(
                    address=int(w1s.data_ptr()),
                    destination_stride=b_w1s,
                    source_offset=b_w1 + b_w2,
                    nbytes=b_w1s,
                ),
                StridedFieldSpec(
                    address=int(w2s.data_ptr()),
                    destination_stride=b_w2s,
                    source_offset=b_w1 + b_w2 + b_w1s,
                    nbytes=b_w2s,
                ),
            )
            specs.append(
                StridedInitializerSpec(
                    source_path=str(seg_paths[seg_idx].resolve()),
                    source_offset=base_offset,
                    record_stride=layout.slab_bytes,
                    record_count=E,
                    fields=fields,
                    payload_name=f"extents-{channel_name}-seg-{seg_idx}",
                )
            )
        return tuple(specs)

    def finalize(self) -> tuple[Path, tuple[Path, ...], ExpertSlabLayout]:
        """Flush segment files and write the packed 24-byte little-endian directory."""
        if self._finalized:
            assert self.layout is not None
            return self._dir_path, tuple(self._seg_paths), self.layout
        attached = max(len(self.layer_scales), len(self._resident_layers))
        if self.layout is None or attached != self.config.num_layers:
            raise RuntimeError(f"expected {self.config.num_layers} ingested layers, found {attached}")
        manifest_data = {
            "num_layers": self.config.num_layers,
            "num_experts": self.config.num_experts,
            "intermediate_size": self.config.intermediate_size,
            "rank": self.config.rank,
            "world_size": self.config.world_size,
            "slab_bytes": self.layout.slab_bytes,
            "b_w1": self.layout.b_w1,
            "b_w2": self.layout.b_w2,
            "b_w1s": self.layout.b_w1s,
            "b_w2s": self.layout.b_w2s,
            "scales_version": SCALES_CACHE_VERSION,
            "a4_prefill_scales": self.layout.template_a4_prefill_scales,
            "segments": [p.name for p in self._seg_paths],
        }
        if not self._reuse_existing:
            if self._cur_seg_file is not None:
                self._cur_seg_file.flush()
                self._cur_seg_file.close()
                self._cur_seg_file = None
            with self._dir_path.open("wb") as df:
                for seg_idx, rel_off, nbytes in self._dir_entries:
                    df.write(struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes))
            self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        if len(self._scales_to_save) == self.config.num_layers:
            torch.save(
                {
                    "version": SCALES_CACHE_VERSION,
                    "a4_prefill_scales": self.layout.template_a4_prefill_scales,
                    "num_experts": self.config.num_experts,
                    "layers": self._scales_to_save,
                },
                self._scales_path,
            )
            if self._reuse_existing:
                self._manifest_path.write_text(json.dumps(manifest_data, indent=2))
        self._finalized = True
        return self._dir_path, tuple(self._seg_paths), self.layout

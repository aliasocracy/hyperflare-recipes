# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo target, DSpark draft, and SM103 Parallax tier configuration."""

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41.sm103 import DynamicExpertMoverConfig

PAGE_TOKENS = 128
DSPARK_DIRECTORY = "dspark"
DSPARK_REPOSITORY = "Amazon-FMR/Ergo-dspark"


@dataclass(frozen=True)
class AttentionGeometry:
    """Per-layer GQA attention dimensions and rotary/sliding-window semantics."""

    heads: int
    kv_heads: int
    head_dim: int
    theta: float
    window: int
    apply_rope: bool

    def local(self, shard: TensorParallelShard) -> tuple[int, int]:
        shard.partition(self.heads)
        first, last = shard.replicated_partition(self.kv_heads)
        return self.heads // shard.world_size, last - first


@dataclass(frozen=True)
class DSparkConfig:
    """Validated configuration for Amazon-FMR/Ergo-dspark."""

    text: dict

    @classmethod
    def load(cls, path: str | Path, target: dict) -> "DSparkConfig":
        return cls.from_dict(json.loads((Path(path) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, text: dict, target: dict) -> "DSparkConfig":
        dflash = text.get("dflash_config", {})
        layers = tuple(dflash.get("target_layer_ids", ()))
        num_layers = text.get("num_hidden_layers", 0)
        if (text.get("architectures") != ["DSparkDraftModel"]
                or text.get("hidden_size") != target["hidden_size"]
                or text.get("vocab_size") != target["vocab_size"]
                or text.get("hidden_act") != "silu"
                or text.get("attention_bias")
                or num_layers <= 0
                or text.get("layer_types") != ["sliding_attention"] * num_layers
                or text.get("sliding_window", 0) <= 0
                or text.get("sliding_window", 0) % PAGE_TOKENS != 0
                or not 2 <= text.get("block_size", 0) <= 8
                or not layers
                or layers != tuple(sorted(set(layers)))
                or any(not 0 <= i < target["num_hidden_layers"] for i in layers)
                or not 0 <= dflash.get("mask_token_id", -1) < target["vocab_size"]):
            raise ValueError("unsupported Ergo DSpark draft geometry")
        return cls(text)

    @property
    def target_layers(self) -> tuple[int, ...]:
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def noise_token(self) -> int:
        return int(self.text["dflash_config"]["mask_token_id"])

    @property
    def block_size(self) -> int:
        return int(self.text["block_size"])

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def hidden_size(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def intermediate_size(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def markov_rank(self) -> int:
        return int(self.text.get("markov_rank", self.text["dflash_config"].get("markov_rank", 0)))

    @property
    def has_confidence_head(self) -> bool:
        return bool(self.text.get("enable_confidence_head", self.text["dflash_config"].get("enable_confidence_head", False)))

    @property
    def attention(self) -> AttentionGeometry:
        c = self.text
        return AttentionGeometry(
            heads=int(c["num_attention_heads"]),
            kv_heads=int(c["num_key_value_heads"]),
            head_dim=int(c["head_dim"]),
            theta=float(c.get("rope_theta", 1_000_000.0)),
            window=int(c["sliding_window"]),
            apply_rope=True,
        )


@dataclass(frozen=True)
class ModelConfig:
    """Validated configuration for Amazon-FMR/Ergo."""

    text: dict
    draft: DSparkConfig | None = None

    @classmethod
    def load(cls, snapshot: str | Path, *, draft_checkpoint: str | Path | None = None) -> "ModelConfig":
        snapshot = Path(snapshot)
        text = json.loads((snapshot / "config.json").read_text())
        draft = None
        if draft_checkpoint is not None:
            draft = DSparkConfig.load(draft_checkpoint, text)
        elif (snapshot / DSPARK_DIRECTORY / "config.json").is_file():
            draft = DSparkConfig.load(snapshot / DSPARK_DIRECTORY, text)
        return cls.from_dict(text, draft=draft)

    @classmethod
    def from_dict(cls, text: dict, *, draft: DSparkConfig | None = None) -> "ModelConfig":
        if text.get("model_type") != "ergo" or text.get("architectures") != ["ErgoForCausalLM"]:
            raise ValueError("Ergo preparation requires ErgoForCausalLM")
        quant = text.get("quantization_config", {})
        if quant.get("quant_method") != "mxfp4":
            raise ValueError("Ergo SM103 preparation requires MXFP4 routed experts")
        if (text.get("moe_routing_method") != "sigmoid_topk"
                or not text.get("moe_expert_output_rms_norm", False)
                or text.get("tie_word_embeddings", False)):
            raise ValueError("unsupported Ergo routing, normalization, or embedding configuration")
        hidden = int(text["hidden_size"])
        intermediate = int(text["moe_intermediate_size"])
        head_dim = int(text["head_dim"])
        heads = int(text["num_attention_heads"])
        kv_heads = int(text["num_key_value_heads"])
        window = int(text["local_attention_window"])
        if (hidden % 128 != 0 or intermediate % 128 != 0
                or head_dim <= 0 or (head_dim & (head_dim - 1)) != 0
                or heads % kv_heads != 0 or window <= 0 or window % PAGE_TOKENS != 0):
            raise ValueError("Ergo requires 128-aligned FFN widths, power-of-two head_dim, and 128-aligned local window")
        return cls(text=text, draft=draft)

    @property
    def layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def dense_layers(self) -> int:
        return int(self.text.get("num_dense_blocks", 1))

    @property
    def hidden_size(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def first_dense_intermediate_size(self) -> int:
        return int(self.text["first_dense_intermediate_size"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text["moe_intermediate_size"])

    @property
    def shared_intermediate_size(self) -> int:
        return int(self.text["shared_intermediate_size"])

    @property
    def num_experts(self) -> int:
        return int(self.text["num_experts"])

    @property
    def top_k(self) -> int:
        return int(self.text["num_experts_per_tok"])

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.text["moe_routed_scaling_factor"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def global_attention_every_n(self) -> int:
        return int(self.text["global_attention_every_n_layers"])

    @property
    def local_attention_window(self) -> int:
        return int(self.text["local_attention_window"])

    @property
    def max_position_embeddings(self) -> int:
        return int(self.text["max_position_embeddings"])

    def is_moe_layer(self, layer: int) -> bool:
        return layer >= self.dense_layers

    def is_global_layer(self, layer: int) -> bool:
        return (layer + 1) % self.global_attention_every_n == 0

    def is_sliding_layer(self, layer: int) -> bool:
        return not self.is_global_layer(layer)

    def attention(self, layer: int) -> AttentionGeometry:
        c = self.text
        is_global = self.is_global_layer(layer)
        return AttentionGeometry(
            heads=int(c["num_attention_heads"]),
            kv_heads=int(c["num_key_value_heads"]),
            head_dim=int(c["head_dim"]),
            theta=float(c["rope_theta"]),
            window=-1 if is_global else int(c["local_attention_window"]),
            apply_rope=not is_global,
        )


@dataclass(frozen=True)
class ErgoSM103Config:
    """TP1 SM103 Parallax tiering, inline 1-bit CSF, online MXFP8/NVFP4, and split-tier sparse MoE settings."""

    placements: tuple[tuple[str, ExpertPlacement], ...]
    host_lane_clusters: int = 6
    prefill_staging: PrefillExpertStaging | None = None
    context: int | None = None
    dynamic_mover: DynamicExpertMoverConfig | None = None
    inline_csf: bool = True
    host_embed_tokens: bool = True
    online_mxfp8: bool = True
    stream_overlap: bool = True
    urgent_lookahead: bool = True
    split_tier: bool = False
    hbm_down_experts: int = 24
    hbm_down_by_layer: tuple[tuple[str, int], ...] = ()
    nvfp4_shared: bool = False
    nvfp4_dspark_mlp: bool = False

    def hbm_down_for(self, name: str) -> int:
        for layer_name, count in self.hbm_down_by_layer:
            if layer_name == name:
                return count
        return self.hbm_down_experts

    @classmethod
    def calibrated(cls, *, context: int | None = None, split_tier: bool = True) -> "ErgoSM103Config":
        """Load the bundled multi-domain calibrated heterogeneous GB300 placement for 64-layer Ergo."""
        asset = "sm103_split_tier_gb300.json" if split_tier else "sm103_calibrated_gb300.json"
        path = Path(__file__).with_name("assets") / asset
        cfg = cls.load(path)
        if context is not None and cfg.context != context:
            return cls(
                placements=cfg.placements,
                host_lane_clusters=cfg.host_lane_clusters,
                prefill_staging=cfg.prefill_staging,
                context=context,
                dynamic_mover=cfg.dynamic_mover,
                inline_csf=cfg.inline_csf,
                host_embed_tokens=cfg.host_embed_tokens,
                online_mxfp8=cfg.online_mxfp8,
                stream_overlap=cfg.stream_overlap,
                urgent_lookahead=cfg.urgent_lookahead,
                split_tier=cfg.split_tier,
                hbm_down_experts=cfg.hbm_down_experts,
                hbm_down_by_layer=cfg.hbm_down_by_layer,
                nvfp4_shared=cfg.nvfp4_shared,
                nvfp4_dspark_mlp=cfg.nvfp4_dspark_mlp,
            )
        return cfg

    @classmethod
    def uniform(
        cls,
        model: ModelConfig,
        *,
        hbm_experts_per_layer: int = 102,
        dynamic_cache_experts: int = 54,
        dynamic_mover: DynamicExpertMoverConfig | None = DynamicExpertMoverConfig(
            worker_sm_count=8,
            spare_slots=1,
            decay_shift=6,
            promote_threshold=384,
            min_age_steps=16,
            interval_steps=2,
            cooldown_steps=16,
            max_enqueues=2,
        ),
        inline_csf: bool = True,
        host_embed_tokens: bool = True,
        host_lane_clusters: int = 6,
        online_mxfp8: bool = True,
        stream_overlap: bool = True,
        urgent_lookahead: bool = True,
        prefill_staging: PrefillExpertStaging | None = None,
        context: int | None = None,
        split_tier: bool = False,
        hbm_down_experts: int = 24,
        nvfp4_shared: bool = False,
        nvfp4_dspark_mlp: bool = False,
    ) -> "ErgoSM103Config":
        """Build a uniform per-layer HBM/Grace placement for all MoE layers in ``model``.

        When ``split_tier`` is enabled, static L1-only ``up_proj`` lives in HBM for
        ``hbm_experts_per_layer`` experts and in Grace for the rest, while neuron-major
        ``down_proj`` keeps only the hottest ``hbm_down_experts`` in HBM and the rest in Grace,
        requiring no dynamic mover and leaving all SMs for compute.

        Otherwise, when ``dynamic_mover`` is enabled, ``pinned = max(0, hbm_experts_per_layer - dynamic_cache_experts)``
        experts are HBM-only (not duplicated in Grace LPDDR5X, keeping host memory under 400 GiB across
        all 63 layers), while the remaining ``experts - pinned`` experts live in Grace host memory and
        compete dynamically for the remaining ``dynamic_cache_experts + spare_slots`` HBM slots.
        """
        experts = model.num_experts
        if type(hbm_experts_per_layer) is not int or not 1 <= hbm_experts_per_layer <= experts:
            raise ValueError(f"hbm_experts_per_layer must be in [1, {experts}]")
        if type(dynamic_cache_experts) is not int or dynamic_cache_experts < 1:
            raise ValueError("dynamic_cache_experts must be a positive integer")
        effective_mover = None if (hbm_experts_per_layer == experts or split_tier) else dynamic_mover
        effective_hbm_down = min(hbm_down_experts, hbm_experts_per_layer) if split_tier else hbm_down_experts
        all_experts = tuple(range(experts))
        placements = []
        for layer in range(model.dense_layers, model.layers):
            if hbm_experts_per_layer == experts:
                placement = ExpertPlacement(experts, (), all_experts)
            elif effective_mover is not None:
                pinned = max(0, hbm_experts_per_layer - dynamic_cache_experts)
                placement = ExpertPlacement(
                    experts,
                    tuple(range(pinned, experts)),
                    tuple(range(hbm_experts_per_layer)),
                )
            else:
                placement = ExpertPlacement(
                    experts,
                    tuple(range(hbm_experts_per_layer, experts)),
                    tuple(range(hbm_experts_per_layer)),
                )
            placements.append((f"layers.{layer}.feed_forward", placement))
        return cls(
            placements=tuple(placements),
            host_lane_clusters=host_lane_clusters,
            prefill_staging=prefill_staging,
            context=context,
            dynamic_mover=effective_mover,
            inline_csf=inline_csf,
            host_embed_tokens=host_embed_tokens,
            online_mxfp8=online_mxfp8,
            stream_overlap=stream_overlap,
            urgent_lookahead=urgent_lookahead and effective_mover is not None,
            split_tier=split_tier,
            hbm_down_experts=effective_hbm_down,
            nvfp4_shared=nvfp4_shared,
            nvfp4_dspark_mlp=nvfp4_dspark_mlp,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ErgoSM103Config":
        path = Path(path).resolve(strict=True)
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("placements"), dict):
            raise ValueError("Ergo SM103 config requires version 1 and a placements mapping")
        placements = tuple(
            (name, ExpertPlacement(rows["experts"], tuple(rows["host"]), tuple(rows["hbm"])))
            for name, rows in value["placements"].items()
        )
        hbm_down_by_layer = tuple(
            (name, int(rows["hbm_down"]))
            for name, rows in value["placements"].items()
            if "hbm_down" in rows and rows["hbm_down"] is not None
        )
        staging = value.get("prefill_staging")
        if staging is not None:
            staging = PrefillExpertStaging(**staging)
        mover = value.get("dynamic_mover")
        if mover is not None:
            mover = DynamicExpertMoverConfig(**mover)
        return cls(
            placements=placements,
            host_lane_clusters=int(value.get("host_lane_clusters", 6)),
            prefill_staging=staging,
            context=value.get("context"),
            dynamic_mover=mover,
            inline_csf=bool(value.get("inline_csf", True)),
            host_embed_tokens=bool(value.get("host_embed_tokens", True)),
            online_mxfp8=bool(value.get("online_mxfp8", True)),
            stream_overlap=bool(value.get("stream_overlap", True)),
            urgent_lookahead=bool(value.get("urgent_lookahead", mover is not None)),
            split_tier=bool(value.get("split_tier", False)),
            hbm_down_experts=int(value.get("hbm_down_experts", 24)),
            hbm_down_by_layer=hbm_down_by_layer,
            nvfp4_shared=bool(value.get("nvfp4_shared", False)),
            nvfp4_dspark_mlp=bool(value.get("nvfp4_dspark_mlp", False)),
        )

    def __post_init__(self):
        if (not isinstance(self.placements, tuple) or not self.placements
                or len(dict(self.placements)) != len(self.placements)):
            raise ValueError("Ergo SM103 config requires distinct named expert placements")
        if self.context is not None and (
                type(self.context) is not int or not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS):
            raise ValueError("Ergo SM103 context must be 128-aligned in [128, 1048576]")
        if type(self.host_lane_clusters) is not int or not 0 <= self.host_lane_clusters < 76:
            raise ValueError("Ergo SM103 host_lane_clusters must be in [0, 75]")
        if (type(self.online_mxfp8) is not bool or type(self.stream_overlap) is not bool
                or type(self.urgent_lookahead) is not bool
                or type(self.split_tier) is not bool
                or type(self.nvfp4_shared) is not bool
                or type(self.nvfp4_dspark_mlp) is not bool):
            raise ValueError("Ergo SM103 boolean flags must be booleans")
        if type(self.hbm_down_experts) is not int or self.hbm_down_experts < 0:
            raise ValueError("Ergo SM103 hbm_down_experts must be a nonnegative integer")
        if self.split_tier:
            if self.dynamic_mover is not None:
                raise ValueError("Ergo SM103 split_tier requires dynamic_mover=None")
            for name, placement in self.placements:
                layer_hbm_down = self.hbm_down_for(name)
                if type(layer_hbm_down) is not int or layer_hbm_down < 0 or layer_hbm_down > len(placement.hbm):
                    raise ValueError(
                        f"{name}: hbm_down ({layer_hbm_down}) must be in [0, {len(placement.hbm)}]"
                    )
                if set(placement.host) & set(placement.hbm):
                    raise ValueError(f"{name}: split_tier requires disjoint host and HBM up_proj sets")
        if self.dynamic_mover is not None:
            for name, placement in self.placements:
                if placement.host and len(placement.hbm) + self.dynamic_mover.spare_slots > placement.experts:
                    raise ValueError(f"{name}: HBM active slots plus spare_slots exceeds total canonical experts")

    def validate_model(self, model: ModelConfig) -> None:
        expected = {f"layers.{i}.feed_forward": model.num_experts for i in range(model.dense_layers, model.layers)}
        if {name: placement.experts for name, placement in self.placements} != expected:
            raise ValueError("Ergo SM103 placements must cover every MoE layer with matching expert count")

    def to_dict(self) -> dict:
        down_map = dict(self.hbm_down_by_layer)
        placements_dict = {}
        for name, placement in self.placements:
            entry = placement.to_dict()
            if name in down_map:
                entry["hbm_down"] = down_map[name]
            placements_dict[name] = entry
        result = {
            "version": 1,
            "placements": placements_dict,
            "host_lane_clusters": self.host_lane_clusters,
            "inline_csf": self.inline_csf,
            "host_embed_tokens": self.host_embed_tokens,
            "online_mxfp8": self.online_mxfp8,
            "stream_overlap": self.stream_overlap,
            "urgent_lookahead": self.urgent_lookahead,
            "split_tier": self.split_tier,
            "hbm_down_experts": self.hbm_down_experts,
            "nvfp4_shared": self.nvfp4_shared,
            "nvfp4_dspark_mlp": self.nvfp4_dspark_mlp,
        }
        if self.prefill_staging is not None:
            result["prefill_staging"] = self.prefill_staging.to_dict()
        if self.context is not None:
            result["context"] = self.context
        if self.dynamic_mover is not None:
            result["dynamic_mover"] = self.dynamic_mover.to_dict()
        return result

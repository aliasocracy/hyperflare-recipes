"""Export Inkling-2-Small Pure 1-GPU GB300 (SM103) + Grace Parallax core (FP8 KV + DSpark)."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

SNAP = Path("/data/checkpoints/Inkling-2-Small-NVFP4-CSF")
DEFAULT_OUT = Path("/data/checkpoints/flare/inkling2-parallax")
DEFAULT_KCACHE = Path("/data/checkpoints/flare-research/kernels-sm103")
DEFAULT_CONFIG = Path(__file__).with_name("flare-inkling2-parallax-export.toml")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, default=SNAP)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--kernel-cache", type=Path, default=DEFAULT_KCACHE)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--hbm-active-slots", type=int, default=224)
    p.add_argument("--spare-slots", type=int, default=2)
    p.add_argument("--full-hbm-layers", type=str, default="")
    p.add_argument("--pre-expanded-hbm-scales", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mxfp8-attention", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mxfp8-lm-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--host-embed-tokens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--prefill-stage-mode",
        type=str,
        choices=("selective", "pingpong", "off"),
        default="selective",
    )
    p.add_argument("--selective-stage-min-tokens", type=int, default=128)
    p.add_argument("--context", type=int, default=1048576)
    p.add_argument("--prefill-chunk", type=int, default=16384)
    p.add_argument("--max-active", type=int, default=16)
    p.add_argument("--decoder-layers", type=int, default=None)
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--image-concurrency", type=int, default=4)
    p.add_argument("--no-drafting", action="store_true")
    p.add_argument("--draft-head-quant", type=str, default="mxfp8")
    p.add_argument("--markov-head-quant", type=str, default="mxfp8")
    p.add_argument("--snapshot-budget-gib", type=float, default=2.0)
    p.add_argument("--token-capacity", type=int, default=128)
    p.add_argument("--graph-budget", type=int, default=32)
    p.add_argument("--skip-moe-autotune", action="store_true")
    return p


def main():
    args = build_parser().parse_args()

    from hyperflare_recipes.recipes.inkling2_parallax.bootstrap import (
        ParallaxPreparationConfig,
        prepare_single_gpu,
    )
    from ignition.cli.config import Configuration
    from ignition.development import publisher as dev_publisher
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.model_core import export_core
    from ignition.preparation.module_images import ModuleImages
    from ignition.progress import StartupProgress

    tag = args.tag or f"gb300-parallax-{datetime.now().strftime('%Y%m%d%H%M')}"
    cores_root = args.output_root / "cores"
    core_dir = cores_root / "models" / "Inkling-2-Small-NVFP4-CSF" / tag
    staging_dir = args.output_root / "staging"
    core_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    args.kernel_cache.mkdir(parents=True, exist_ok=True)

    full_layers = tuple(
        int(tok.strip()) for tok in args.full_hbm_layers.split(",") if tok.strip()
    )
    config = ParallaxPreparationConfig(
        devices=(0,),
        context=args.context,
        prefill_chunk_size=args.prefill_chunk,
        max_active=args.max_active,
        decoder_layers=args.decoder_layers,
        hbm_active_slots=args.hbm_active_slots,
        spare_slots=args.spare_slots,
        full_hbm_layers=full_layers,
        pre_expanded_hbm_scales=args.pre_expanded_hbm_scales,
        mxfp8_attention=args.mxfp8_attention,
        mxfp8_lm_head=args.mxfp8_lm_head,
        host_embed_tokens=args.host_embed_tokens,
        prefill_stage_mode=args.prefill_stage_mode,
        selective_stage_min_tokens=args.selective_stage_min_tokens,
        vision_enabled=not args.no_vision,
        image_concurrency=args.image_concurrency,
        drafting=not args.no_drafting,
        draft_head_quantization=(None if args.no_drafting or args.draft_head_quant == "none" else args.draft_head_quant),
        markov_head_quantization=(None if args.no_drafting or args.markov_head_quant == "none" else args.markov_head_quant),
        speculative_widths=(1, 2, 4, 8) if not args.no_drafting else (1,),
        speculative_token_capacity=args.token_capacity if not args.no_drafting else None,
        speculative_graph_budget=args.graph_budget,
        snapshot_budget_bytes=int(args.snapshot_budget_gib * (1 << 30)),
        kernel_cache=args.kernel_cache,
        retain_graphs=True,
        compile_decoder=False,
        compile_workers=16,
        autotune_effort="off",
        headroom_bytes=2 << 30,
        autotune_moe=not args.skip_moe_autotune,
    )

    configuration = Configuration.load(args.config)
    signer = dev_publisher(configuration)

    class _Progress(StartupProgress):
        def __call__(self, msg):
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    progress = _Progress()
    t0 = time.monotonic()
    print(
        f"Exporting Inkling-2-Small Pure 1-GPU Parallax -> {core_dir}\n"
        f"  hbm_slots={args.hbm_active_slots}+{args.spare_slots}/384, stage_mode={args.prefill_stage_mode}, "
        f"layers={args.decoder_layers or 48}, context={args.context}, prefill_chunk={args.prefill_chunk}, "
        f"max_active={args.max_active}, vision={not args.no_vision}, drafting={not args.no_drafting}",
        flush=True,
    )

    import json
    import torch

    recorder = ModuleImages()
    with export_options(cores_root, kernel_cache=args.kernel_cache):
        with recorder:
            torch.cuda.set_device(0)
            storage = CoreStorage(world=1)
            with storage:
                prepared = prepare_single_gpu(
                    args.snapshot,
                    config,
                    progress=progress,
                    core_storage=storage,
                )
                with prepared:
                    print(f"\nPreparation finished in {time.monotonic() - t0:.1f}s!", flush=True)
                    print("Memory report:", json.dumps(prepared.memory_report, indent=2, default=str), flush=True)
                    options = {
                        "model_id": "Inkling-2-Small-NVFP4-CSF",
                        "served_names": ["Inkling-2-Small-NVFP4-CSF", "inkling-2-small"],
                        "reserve_bytes": 1 << 30,
                        "queue_capacity": 4 * config.max_active,
                        "frontend_workers": config.max_active,
                        "max_body_bytes": max(config.context * 16, 128 << 20),
                        "context_hint": "context is limited by the checkpoint and available cache capacity",
                        "capacity_hint": "--max-concurrency sets the request limit",
                    }
                    t_exp = time.monotonic()
                    result = export_core(
                        prepared,
                        recorder,
                        storage,
                        core_dir,
                        options=options,
                        publisher=signer,
                        progress=progress,
                        staging=staging_dir,
                    )
                    print(
                        f"\nExported Parallax core in {time.monotonic() - t_exp:.1f}s -> {result.entry_path}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()

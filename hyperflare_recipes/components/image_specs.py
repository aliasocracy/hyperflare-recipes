# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe-owned ImageProcessorSpec definitions for official Hyperflare vision recipes."""

from ignition.preparation.frontend import ImageProcessorSpec

_QWEN_OPTIONAL_PROCESSOR_FIELDS = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}

INKLING2_IMAGE_SPEC = ImageProcessorSpec(
    profile="padded_grid",
    label="padded-grid",
    processor_fields={"processor_class": "Inkling2Processor"},
    image_processor_key="image_processor",
    image_processor_fields={
        "image_processor_type": "Inkling2ImageProcessor",
        "size": {"height": 40, "width": 40},
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "rescale_factor": 1 / 255,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    image_processor_exact_keys=True,
    model_types=("inkling2", "inkling2_loop"),
    vision_fields={
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "posemb_grid_size": 32,
        "temporal_patch_size": 2,
    },
    default_preprocessor="processor_config.json",
)

GLM53_IMAGE_SPEC = ImageProcessorSpec(
    profile="glm",
    label="GLM",
    processor_fields={"processor_class": "Glm5NextProcessor"},
    image_processor_key="image_processor",
    image_processor_fields={
        "image_processor_type": "Glm5NextImageProcessor",
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "patch_expand_factor": 1,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    },
    image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
    model_fields={"model_type": "glm5_next", "image_token_id": 154854, "video_token_id": 154855},
    vision_fields={
        "patch_size": 14,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
    },
    default_preprocessor="processor_config.json",
)

NEMOTRON_RADIO_IMAGE_SPEC = ImageProcessorSpec(
    profile="radio",
    label="RADIO",
    image_processor_fields={
        "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor",
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "max_model_len": 16384,
        "min_num_patches": 1024,
        "max_num_patches": 13312,
        "norm_mean": [0.48145466, 0.4578275, 0.40821073],
        "norm_std": [0.26862954, 0.26130258, 0.27577711],
    },
    model_fields={
        "patch_size": 16,
        "downsample_ratio": 0.5,
        "ps_version": "v2",
        "img_context_token_id": 18,
    },
    vision_fields={"max_img_size": 2048, "patch_size": 16},
)

KIMI_MOONVIT_IMAGE_SPEC = ImageProcessorSpec(
    profile="moonvit",
    label="MoonViT",
    image_processor_key="media_proc_cfg",
    image_processor_fields={
        "in_patch_limit": 65536,
        "patch_size": 14,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "merge_kernel_size": 2,
        "fixed_output_tokens": None,
        "patch_limit_on_one_side": 512,
        "transparent_bg_fill_stage": "after_resize",
        "transparent_bg_config": {
            "pattern": "chessboard",
            "chessboard_square_size": 8,
            "chessboard_square_on_top_left": True,
            "chessboard_white_value": 255,
            "chessboard_gray_value": 180,
        },
    },
    vision_fields={
        "patch_size": 14,
        "init_pos_emb_height": 64,
        "init_pos_emb_width": 64,
        "pos_emb_interpolation_mode": "bilinear",
        "merge_kernel_size": [2, 2],
    },
)

DEEPSEEK4_IMAGE_SPEC = ImageProcessorSpec(
    profile="deepseek4",
    label="DeepSeek",
    image_processor_fields={
        "image_processor_type": "DeepSeekV4ImageProcessor",
        "patch_size": 14,
        "merge_size": 3,
        "max_image_tokens": 384,
        "min_pixels": 147456,
        "max_width_height_ratio": 8,
    },
    model_fields={
        "vision_patch_size": 14,
        "vision_downsample_ratio": 3,
        "vision_max_n_token": 384,
        "vision_min_pixels": 147456,
        "vision_max_wh_ratio": 8,
    },
)


def _extract_deepseek_row_major(_image, model):
    vision = model["vision_config"]
    return {"min_pixels": vision["min_pixels"], "max_tokens": vision["max_image_tokens"]}


DEEPSEEK41_IMAGE_SPEC = ImageProcessorSpec(
    profile="deepseek_row_major",
    label="DeepSeek row-major",
    vision_fields={
        "patch_size": 14,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
    requires_preprocessor=False,
    extract=_extract_deepseek_row_major,
)


def _extract_qwen(_image, model):
    return {
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "position_side": 48,
        "image_token_id": model["image_token_id"],
        "video_token_id": model["video_token_id"],
    }


def qwen_image_spec(
    model_type: str = "qwen4_exp",
    *,
    processor_class: str = "Qwen3VLProcessor",
) -> ImageProcessorSpec:
    """Build a recipe-owned Qwen VL ImageProcessorSpec requiring ``model_type``."""
    return ImageProcessorSpec(
        profile="qwen",
        label="",
        image_processor_fields={
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
            "processor_class": processor_class,
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
        },
        image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
        size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
        model_fields={"model_type": model_type},
        vision_fields={
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 2304,
        },
        extract=_extract_qwen,
    )


QWEN38_IMAGE_SPEC = qwen_image_spec("qwen4_exp")
QWEN4_IMAGE_SPEC = qwen_image_spec("qwen4_moe", processor_class="Qwen4VLProcessor")
QWEN38_DENSE_IMAGE_SPEC = qwen_image_spec("qwen3_5")


def _extract_mimo(image, _model):
    return {
        "min_pixels": image.get("min_pixels"),
        "max_pixels": image.get("max_pixels"),
        "image_mean": image.get("image_mean"),
        "image_std": image.get("image_std"),
    }


MIMO_V2_IMAGE_SPEC = ImageProcessorSpec(
    profile="mimo",
    label="",
    image_processor_fields={
        "processor_class": "Qwen2_5_VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessor",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
    model_fields={"model_type": "mimo_v2", "image_token_id": 151655},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
    },
    extract=_extract_mimo,
)

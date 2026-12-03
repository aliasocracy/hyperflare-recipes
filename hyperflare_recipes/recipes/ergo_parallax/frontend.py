# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo prompt syntax, reasoning framing, tool-call tags, and template assets."""

import hashlib
from pathlib import Path

from tokenizers import Tokenizer

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import prepare_frontend as _prepare_frontend

# SHA-256 of upstream Amazon-FMR/Ergo chat_template.jinja
# (revision 5700ec7df58ec686f71aff5705e640c03aa530f9). The bundled
# assets/chat_template.jinja is a Helios-VM-compatible rewrite (replacing Python
# dict `**` unpacking, `selectattr`, `map`, and filtered `for` loops) that
# produces byte-identical prompts and adds `{%- mark -%}` turn boundaries.
UPSTREAM_CHAT_TEMPLATE_SHA256 = (
    "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"
)

# Control and special token IDs in Amazon-FMR/Ergo tokenizer.json.
CONTROL_TOKEN_IDS = {
    "<pad>": 0,
    "<eos>": 1,
    "<bos>": 2,
    "<unk>": 3,
    "<mask>": 4,
    "<ctrl0>": 7,
    "<ctrl1>": 8,
    "<ctrl2>": 9,
    "<ctrl3>": 10,
    "<ctrl4>": 11,
    "<ctrl100>": 248,
}

EOS_TOKEN_IDS = (1, 248)

FRONTEND = c.frontend(
    tools=p.TAGGED_JSON,
    tool_open="<ctrl3>",
    tool_close="<ctrl4>",
    reasoning_open="<ctrl1>",
    reasoning_close="<ctrl2>",
    wrapping_newlines=0,
    terminal_markers=["<ctrl3>"],
    assistant_marker="Assistant<ctrl0>",
    message_end_markers=["<ctrl100>", "<eos>"],
    prefix_boundary=None,
)


def prepare_frontend(snapshot: str | Path, *, eos_token_ids) -> dict:
    """Validate Ergo special token IDs and build Ignition frontend metadata."""
    snapshot = Path(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for marker, expected in CONTROL_TOKEN_IDS.items():
        if tokenizer.token_to_id(marker) != expected:
            raise ValueError(f"Ergo requires {marker} token ID {expected}")
    eos_list = [eos_token_ids] if type(eos_token_ids) is int else list(eos_token_ids)
    return _prepare_frontend(
        snapshot,
        eos_token_ids=list(dict.fromkeys([*eos_list, *EOS_TOKEN_IDS])),
    )


def runtime_assets(snapshot: str | Path) -> dict:
    """Return tokenizer and Helios-compatible chat-template asset records with SHA-256 digests."""
    snapshot = Path(snapshot)
    tokenizer = snapshot / "tokenizer.json"
    with tokenizer.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    upstream = snapshot / "chat_template.jinja"
    upstream_digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    if upstream_digest != UPSTREAM_CHAT_TEMPLATE_SHA256:
        raise ValueError(
            f"checkpoint chat template does not match expected Amazon-FMR/Ergo source: "
            f"its SHA-256 is {upstream_digest}, expected {UPSTREAM_CHAT_TEMPLATE_SHA256}"
        )
    bundled = (Path(__file__).with_name("assets") / "chat_template.jinja").read_bytes()
    return {
        "tokenizer": {"path": str(tokenizer), "sha256": digest},
        "chat_template": {
            "text": bundled.decode("utf-8"),
            "sha256": hashlib.sha256(bundled).hexdigest(),
        },
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for verified frontend asset descriptors across recipes."""

import hashlib
from pathlib import Path

import pytest

from hyperflare_recipes.components.frontend_assets import (
    verified_file_asset,
    verified_text_asset,
)


def _assert_sha256(digest: str, expected_bytes: bytes) -> None:
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert digest == hashlib.sha256(expected_bytes).hexdigest()


def test_verified_file_and_text_asset_helpers(tmp_path):
    raw = b'{"model": {"type": "BPE"}}\n'
    file_path = tmp_path / "tokenizer.json"
    file_path.write_bytes(raw)

    descriptor = verified_file_asset(file_path)
    assert descriptor["path"] == str(file_path.absolute())
    assert Path(descriptor["path"]).is_absolute()
    _assert_sha256(descriptor["sha256"], raw)

    blob_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snapshots" / "rev1"
    blob_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_file = blob_dir / "tokenizer.blob"
    blob_file.write_bytes(raw)
    symlink_path = snap_dir / "tokenizer.json"
    symlink_path.symlink_to(Path("..") / ".." / "blobs" / "tokenizer.blob")

    symlink_descriptor = verified_file_asset(symlink_path)
    assert symlink_descriptor["path"] == str(symlink_path)
    _assert_sha256(symlink_descriptor["sha256"], raw)

    with pytest.raises(ValueError, match="nonempty"):
        verified_file_asset("")

    text = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
    inline = verified_text_asset(text)
    assert inline["text"] == text
    _assert_sha256(inline["sha256"], text.encode("utf-8"))

    with pytest.raises(FileNotFoundError):
        verified_file_asset(tmp_path / "missing.json")
    with pytest.raises(TypeError, match="string"):
        verified_text_asset(b"bytes")


def test_inkling2_runtime_assets_include_verified_tokenizer_sha256(tmp_path):
    from hyperflare_recipes.recipes.inkling2.frontend import runtime_assets

    raw = b'{"version": "1.0", "added_tokens": []}\n'
    tok = tmp_path / "tokenizer.json"
    tok.write_bytes(raw)

    assets = runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer"}
    assert assets["tokenizer"]["path"] == str(tok.absolute())
    _assert_sha256(assets["tokenizer"]["sha256"], raw)


def test_minimax_m3_runtime_assets_include_verified_tokenizer_sha256(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.minimax_m3 import frontend as minimax_frontend

    raw = b'{"version": "1.0"}\n'
    tok = tmp_path / "tokenizer.json"
    tok.write_bytes(raw)
    tmpl = tmp_path / "chat_template.jinja"
    tmpl.write_bytes(b"template")

    expected_template = {"text": "marked", "sha256": "a" * 64}
    monkeypatch.setattr(minimax_frontend, "annotated_template_asset", lambda _src, _patch: expected_template)

    assets = minimax_frontend.runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert assets["tokenizer"]["path"] == str(tok.absolute())
    _assert_sha256(assets["tokenizer"]["sha256"], raw)
    assert assets["chat_template"] == expected_template


def test_step5_runtime_assets_include_verified_tokenizer_sha256(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.step5 import frontend as step5_frontend

    raw = b'{"version": "1.0"}\n'
    tok = tmp_path / "tokenizer.json"
    tok.write_bytes(raw)

    expected_template = {"text": "marked", "sha256": "b" * 64}
    monkeypatch.setattr(step5_frontend, "template_asset", lambda _snap: expected_template)

    assets = step5_frontend.runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert assets["tokenizer"]["path"] == str(tok.absolute())
    _assert_sha256(assets["tokenizer"]["sha256"], raw)
    assert assets["chat_template"] == expected_template


def test_kimi3_runtime_assets_include_verified_sha256_for_tokenizer_and_template(tmp_path):
    from tokenizers import Tokenizer, models

    from hyperflare_recipes.recipes.kimi3.tokenizer import runtime_assets

    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "hi": 1}, unk_token="<unk>"))
    saved_tok = tmp_path / "saved_tokenizer.json"
    tokenizer.save(str(saved_tok))
    saved_bytes = saved_tok.read_bytes()

    custom_template = tmp_path / "chat_template.jinja"
    custom_bytes = b"{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
    custom_template.write_bytes(custom_bytes)

    assets = runtime_assets(tokenizer, template=custom_template)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert assets["tokenizer"]["text"].encode("utf-8") == saved_bytes
    _assert_sha256(assets["tokenizer"]["sha256"], saved_bytes)
    assert assets["chat_template"]["path"] == str(custom_template.absolute())
    _assert_sha256(assets["chat_template"]["sha256"], custom_bytes)


def test_ergo_and_muse_spark_runtime_assets_use_verified_helpers(tmp_path, monkeypatch):
    from hyperflare_recipes.recipes.ergo import frontend as ergo_frontend
    from hyperflare_recipes.recipes.muse_spark import frontend as muse_frontend

    raw = b'{"version": "1.0"}\n'
    tok = tmp_path / "tokenizer.json"
    tok.write_bytes(raw)
    upstream_tmpl = tmp_path / "chat_template.jinja"
    upstream_bytes = b"{{ messages }}"
    upstream_tmpl.write_bytes(upstream_bytes)

    monkeypatch.setattr(
        ergo_frontend,
        "UPSTREAM_CHAT_TEMPLATE_SHA256",
        hashlib.sha256(upstream_bytes).hexdigest(),
    )
    ergo_assets = ergo_frontend.runtime_assets(tmp_path)
    assert set(ergo_assets) == {"tokenizer", "chat_template"}
    assert ergo_assets["tokenizer"]["path"] == str(tok.absolute())
    _assert_sha256(ergo_assets["tokenizer"]["sha256"], raw)
    bundled_bytes = (Path(ergo_frontend.__file__).with_name("assets") / "chat_template.jinja").read_bytes()
    assert ergo_assets["chat_template"]["text"].encode("utf-8") == bundled_bytes
    _assert_sha256(ergo_assets["chat_template"]["sha256"], bundled_bytes)

    expected_template = {"text": "marked", "sha256": "c" * 64}
    monkeypatch.setattr(muse_frontend, "annotated_template_asset", lambda _src, _patch: expected_template)
    muse_assets = muse_frontend.runtime_assets(tmp_path)
    assert set(muse_assets) == {"tokenizer", "chat_template"}
    assert muse_assets["tokenizer"]["path"] == str(tok.absolute())
    _assert_sha256(muse_assets["tokenizer"]["sha256"], raw)
    assert muse_assets["chat_template"] == expected_template

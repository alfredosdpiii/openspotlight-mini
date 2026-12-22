from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spotlight_mini.backends.mlx_backend import (
    MlxQwen35Backend,
    clean_mlx_weight_key,
    filter_mlx_weight_keys,
    sanitize_mlx_weights,
    should_keep_mlx_weight_key,
    truncate_mlx_text_config,
)
from spotlight_mini.types import DEPTH_PROFILES, Depth, LinePooling


def test_mlx_weight_key_filtering_and_prefix_normalization() -> None:
    keys = [
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.3.self_attn.q_proj.weight",
        "language_model.layers.11.self_attn.k_proj.weight",
        "model.language_model.layers.12.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.23.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "vision_tower.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "visual.patch_embed.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
        "language_model.lm_head.weight",
    ]
    kept, skipped = filter_mlx_weight_keys(keys, stop_layer=12)
    assert kept == [
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "language_model.model.layers.3.self_attn.q_proj.weight",
        "language_model.layers.11.self_attn.k_proj.weight",
    ]
    assert len(skipped) == 10
    assert clean_mlx_weight_key("model.language_model.embed_tokens.weight") == "embed_tokens.weight"
    assert clean_mlx_weight_key("language_model.model.layers.3.self_attn.q_proj.weight") == (
        "layers.3.self_attn.q_proj.weight"
    )
    assert clean_mlx_weight_key("language_model.layers.11.self_attn.k_proj.weight") == (
        "layers.11.self_attn.k_proj.weight"
    )
    assert clean_mlx_weight_key("model.embed_tokens.weight") == "embed_tokens.weight"
    assert not should_keep_mlx_weight_key("vision_tower.patch_embed.proj.weight", stop_layer=24)
    assert not should_keep_mlx_weight_key("model.visual.patch_embed.weight", stop_layer=24)
    assert not should_keep_mlx_weight_key("mtp.fc.weight", stop_layer=24)
    assert not should_keep_mlx_weight_key("lm_head.weight", stop_layer=24)
    assert not should_keep_mlx_weight_key("model.language_model.layers.12.mlp.up_proj.weight", stop_layer=12)


def test_sanitize_mlx_weights_hf_conv1d_transpose_and_offset_norms() -> None:
    conv_hf = np.arange(8 * 1 * 4, dtype=np.float32).reshape(8, 1, 4)
    raw = {
        "model.language_model.embed_tokens.weight": np.full((4, 8), 0.25, dtype=np.float32),
        "model.language_model.layers.0.input_layernorm.weight": np.zeros(8, dtype=np.float32),
        "model.language_model.layers.0.post_attention_layernorm.weight": np.full(8, 0.5, dtype=np.float32),
        "model.language_model.layers.0.linear_attn.conv1d.weight": conv_hf,
        "model.language_model.layers.0.linear_attn.norm.weight": np.full(8, 2.0, dtype=np.float32),
        "model.language_model.layers.3.self_attn.q_norm.weight": np.full(4, -0.25, dtype=np.float32),
        "model.language_model.layers.3.self_attn.k_norm.weight": np.full(4, 0.75, dtype=np.float32),
        "model.language_model.layers.3.self_attn.q_proj.weight": np.ones((16, 8), dtype=np.float32),
        "model.language_model.layers.12.input_layernorm.weight": np.zeros(8, dtype=np.float32),
        "model.language_model.norm.weight": np.zeros(8, dtype=np.float32),
        "vision_tower.blocks.0.weight": np.ones((2, 2), dtype=np.float32),
        "mtp.layers.0.weight": np.ones((2, 2), dtype=np.float32),
        "lm_head.weight": np.ones((4, 8), dtype=np.float32),
    }

    sanitized = sanitize_mlx_weights(raw, stop_layer=12)

    assert set(sanitized) == {
        "embed_tokens.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "layers.0.linear_attn.conv1d.weight",
        "layers.0.linear_attn.norm.weight",
        "layers.3.self_attn.q_norm.weight",
        "layers.3.self_attn.k_norm.weight",
        "layers.3.self_attn.q_proj.weight",
    }
    assert sanitized["layers.0.linear_attn.conv1d.weight"].shape == (8, 4, 1)
    np.testing.assert_array_equal(
        sanitized["layers.0.linear_attn.conv1d.weight"],
        np.moveaxis(conv_hf, 2, 1),
    )
    np.testing.assert_allclose(sanitized["layers.0.input_layernorm.weight"], np.ones(8, dtype=np.float32))
    np.testing.assert_allclose(
        sanitized["layers.0.post_attention_layernorm.weight"], np.full(8, 1.5, dtype=np.float32)
    )
    np.testing.assert_allclose(sanitized["layers.3.self_attn.q_norm.weight"], np.full(4, 0.75, dtype=np.float32))
    np.testing.assert_allclose(sanitized["layers.3.self_attn.k_norm.weight"], np.full(4, 1.75, dtype=np.float32))
    # Qwen3NextRMSNormGated (linear_attn.norm.weight) must NOT get +1.0.
    np.testing.assert_allclose(sanitized["layers.0.linear_attn.norm.weight"], np.full(8, 2.0, dtype=np.float32))
    np.testing.assert_allclose(sanitized["embed_tokens.weight"], np.full((4, 8), 0.25, dtype=np.float32))
    np.testing.assert_allclose(sanitized["layers.3.self_attn.q_proj.weight"], np.ones((16, 8), dtype=np.float32))


def test_sanitize_mlx_weights_skips_conversions_for_mlx_community_layout() -> None:
    conv_mlx = np.arange(8 * 4 * 1, dtype=np.float32).reshape(8, 4, 1)
    raw = {
        "language_model.model.embed_tokens.weight": np.ones((4, 8), dtype=np.float32),
        "language_model.model.layers.0.input_layernorm.weight": np.full(8, 1.2, dtype=np.float32),
        "language_model.model.layers.0.post_attention_layernorm.weight": np.full(8, 1.3, dtype=np.float32),
        "language_model.model.layers.0.linear_attn.conv1d.weight": conv_mlx,
        "language_model.model.layers.0.linear_attn.norm.weight": np.full(8, 2.0, dtype=np.float32),
        "language_model.model.layers.3.self_attn.q_norm.weight": np.full(4, 1.4, dtype=np.float32),
        "language_model.model.layers.3.self_attn.k_norm.weight": np.full(4, 1.5, dtype=np.float32),
    }

    sanitized = sanitize_mlx_weights(raw, stop_layer=12)

    assert sanitized["layers.0.linear_attn.conv1d.weight"].shape == (8, 4, 1)
    np.testing.assert_array_equal(sanitized["layers.0.linear_attn.conv1d.weight"], conv_mlx)
    np.testing.assert_allclose(sanitized["layers.0.input_layernorm.weight"], np.full(8, 1.2, dtype=np.float32))
    np.testing.assert_allclose(
        sanitized["layers.0.post_attention_layernorm.weight"], np.full(8, 1.3, dtype=np.float32)
    )
    np.testing.assert_allclose(sanitized["layers.0.linear_attn.norm.weight"], np.full(8, 2.0, dtype=np.float32))
    np.testing.assert_allclose(sanitized["layers.3.self_attn.q_norm.weight"], np.full(4, 1.4, dtype=np.float32))
    np.testing.assert_allclose(sanitized["layers.3.self_attn.k_norm.weight"], np.full(4, 1.5, dtype=np.float32))


def test_sanitize_mlx_weights_duck_typed_moveaxis_array() -> None:
    class _DuckArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.shape = arr.shape

        def moveaxis(self, src: int, dst: int) -> _DuckArray:
            return _DuckArray(np.moveaxis(self._arr, src, dst))

        def __add__(self, other: float) -> _DuckArray:
            return _DuckArray(self._arr + other)

    conv = _DuckArray(np.arange(6 * 1 * 3, dtype=np.float32).reshape(6, 1, 3))
    norm = _DuckArray(np.zeros(6, dtype=np.float32))
    out = sanitize_mlx_weights(
        {
            "model.language_model.layers.0.linear_attn.conv1d.weight": conv,
            "model.language_model.layers.0.input_layernorm.weight": norm,
        },
        stop_layer=4,
    )
    assert out["layers.0.linear_attn.conv1d.weight"].shape == (6, 3, 1)
    np.testing.assert_allclose(out["layers.0.input_layernorm.weight"]._arr, np.ones(6, dtype=np.float32))


def test_mlx_config_truncation() -> None:
    raw_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 24,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "hidden_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
        },
        "vision_config": {"depth": 24},
    }
    truncated = truncate_mlx_text_config(raw_cfg, stop_layer=12)
    assert truncated["num_hidden_layers"] == 12
    assert len(truncated["layer_types"]) == 12
    assert truncated["layer_types"][3] == "full_attention"
    assert truncated["layer_types"][11] == "full_attention"
    assert "vision_config" not in truncated


def test_mlx_backend_import_safe_and_clear_error_on_linux() -> None:
    with pytest.raises(RuntimeError, match="mlx"):
        MlxQwen35Backend(max_depth=Depth.LOW)


class _FakeMlxArray:
    def __init__(self, data: Any, dtype: Any = None) -> None:
        if isinstance(data, _FakeMlxArray):
            arr = np.array(data._arr, copy=True)
        else:
            arr = np.array(data, dtype=dtype, copy=True)
        self._arr = arr.astype(dtype) if dtype is not None else arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def size(self) -> int:
        return int(self._arr.size)

    def astype(self, dtype: Any) -> _FakeMlxArray:
        return _FakeMlxArray(self._arr.astype(dtype))

    def reshape(self, *shape: int) -> _FakeMlxArray:
        return _FakeMlxArray(self._arr.reshape(*shape))

    def transpose(self, *axes: int) -> _FakeMlxArray:
        return _FakeMlxArray(self._arr.transpose(*axes))

    def moveaxis(self, src: int, dst: int) -> _FakeMlxArray:
        return _FakeMlxArray(np.moveaxis(self._arr, src, dst))

    def __getitem__(self, item: Any) -> _FakeMlxArray:
        def _unwrap(x: Any) -> Any:
            if isinstance(x, _FakeMlxArray):
                return x._arr
            if isinstance(x, tuple):
                return tuple(_unwrap(v) for v in x)
            return x

        return _FakeMlxArray(self._arr[_unwrap(item)])

    def __add__(self, other: Any) -> _FakeMlxArray:
        rhs = other._arr if isinstance(other, _FakeMlxArray) else other
        return _FakeMlxArray(self._arr + rhs)

    def __mul__(self, other: Any) -> _FakeMlxArray:
        rhs = other._arr if isinstance(other, _FakeMlxArray) else other
        return _FakeMlxArray(self._arr * rhs)

    def __gt__(self, other: Any) -> _FakeMlxArray:
        rhs = other._arr if isinstance(other, _FakeMlxArray) else other
        return _FakeMlxArray(self._arr > rhs)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._arr, dtype=dtype)


class _FakeTokenizer:
    """Whitespace/word-level tokenizer returning exact character offsets."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "\n":
                input_ids.append(1)
                offsets.append((i, i + 1))
                i += 1
            elif text[i].isspace():
                j = i
                while j < n and text[j].isspace() and text[j] != "\n":
                    j += 1
                input_ids.append(2)
                offsets.append((i, j))
                i = j
            else:
                j = i
                while j < n and not text[j].isspace():
                    j += 1
                token = text[i:j]
                tok_id = 3 + (sum(ord(c) for c in token) % 29)
                input_ids.append(tok_id)
                offsets.append((i, j))
                i = j
        out: dict[str, Any] = {"input_ids": input_ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _install_fake_mlx_stack(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_weights: dict[str, _FakeMlxArray],
    call_log: list[tuple[int, bool, Any]],
) -> dict[str, Any]:
    """Install fake mlx + mlx_lm modules matching upstream ml-explore/mlx-lm qwen3_5 API."""
    state: dict[str, Any] = {
        "loaded_weights": None,
        "quantized": None,
        "text_args_cfg": None,
        "layer_calls": [],
    }

    mx_mod = types.ModuleType("mlx.core")
    mx_mod.int32 = np.int32
    mx_mod.float16 = np.float16
    mx_mod.float32 = np.float32
    mx_mod.inf = float("inf")
    mx_mod.array = lambda data, dtype=None: _FakeMlxArray(data, dtype=dtype)
    mx_mod.arange = lambda n: _FakeMlxArray(np.arange(n, dtype=np.int32))
    mx_mod.split = lambda x, sections, axis=-1: [
        _FakeMlxArray(part) for part in np.split(x._arr, sections, axis=axis)
    ]
    mx_mod.concatenate = lambda arrays, axis=0: _FakeMlxArray(
        np.concatenate([a._arr for a in arrays], axis=axis)
    )
    mx_mod.repeat = lambda x, repeats, axis=0: _FakeMlxArray(np.repeat(x._arr, repeats, axis=axis))
    mx_mod.matmul = lambda a, b: _FakeMlxArray(np.matmul(a._arr, b._arr))
    mx_mod.where = lambda cond, a, b: _FakeMlxArray(
        np.where(
            cond._arr,
            a._arr if isinstance(a, _FakeMlxArray) else a,
            b._arr if isinstance(b, _FakeMlxArray) else b,
        )
    )
    mx_mod.load = lambda _path: dict(checkpoint_weights)
    mx_mod.eval = lambda *_args: None

    class FakeKVCache:
        def __init__(self) -> None:
            self.keys: _FakeMlxArray | None = None
            self.values: _FakeMlxArray | None = None
            self.offset: int = 0

        def update_and_fetch(
            self, keys: _FakeMlxArray, values: _FakeMlxArray
        ) -> tuple[_FakeMlxArray, _FakeMlxArray]:
            if self.keys is None or self.offset == 0:
                self.keys = _FakeMlxArray(keys._arr)
                self.values = _FakeMlxArray(values._arr)
            else:
                self.keys = _FakeMlxArray(np.concatenate([self.keys._arr[:, :, : self.offset, :], keys._arr], axis=2))
                self.values = _FakeMlxArray(
                    np.concatenate([self.values._arr[:, :, : self.offset, :], values._arr], axis=2)
                )
            self.offset = int(self.keys.shape[2])
            return self.keys, self.values

    class FakeArraysCache:
        def __init__(self, size: int = 2) -> None:
            self.cache: list[Any] = [None] * size
            self.left_padding: Any = None
            self.lengths: Any = None

    cache_mod = types.ModuleType("mlx_lm.models.cache")
    cache_mod.KVCache = FakeKVCache
    cache_mod.ArraysCache = FakeArraysCache

    nn_mod = types.ModuleType("mlx.nn")

    def _quantize(model: Any, group_size: int = 64, bits: int = 4) -> None:
        state["quantized"] = (group_size, bits)

    nn_mod.quantize = _quantize

    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx_mod
    mlx_pkg.nn = nn_mod

    attn_mod = types.ModuleType("mlx_lm.layers.attention")
    attn_mod.create_attention_mask = lambda h, cache=None: "causal" if h.shape[1] > 1 else None

    rec_mod = types.ModuleType("mlx_lm.layers.recurrent")
    rec_mod.create_ssm_mask = lambda h, cache=None: None

    class FakeTextModelArgs:
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.num_hidden_layers = cfg["num_hidden_layers"]
            self.hidden_size = cfg["hidden_size"]
            self.num_attention_heads = cfg["num_attention_heads"]
            self.num_key_value_heads = cfg["num_key_value_heads"]
            self.head_dim = cfg["head_dim"]
            self.layer_types = cfg["layer_types"]
            self.vocab_size = cfg["vocab_size"]

        @classmethod
        def from_dict(cls, cfg: dict[str, Any]) -> FakeTextModelArgs:
            state["text_args_cfg"] = dict(cfg)
            return cls(cfg)

    class FakeQwen3NextAttention:
        """Matches upstream mlx_lm.models.qwen3_next.layers.Qwen3NextAttention attributes."""

        def __init__(self, args: FakeTextModelArgs, layer_idx: int) -> None:
            self.num_attention_heads = args.num_attention_heads
            self.num_key_value_heads = args.num_key_value_heads
            self.head_dim = args.head_dim
            self.scale = self.head_dim**-0.5
            rng = np.random.default_rng(100 + layer_idx)
            self._wq = rng.standard_normal(
                (args.hidden_size, self.num_attention_heads * self.head_dim * 2)
            ).astype(np.float32) * 0.2
            self._wk = rng.standard_normal(
                (args.hidden_size, self.num_key_value_heads * self.head_dim)
            ).astype(np.float32) * 0.2

        def q_proj(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return _FakeMlxArray(x._arr @ self._wq)

        def k_proj(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return _FakeMlxArray(x._arr @ self._wk)

        def q_norm(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return x

        def k_norm(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return x

        def rope(self, x: _FakeMlxArray, offset: int = 0) -> _FakeMlxArray:
            arr = x._arr.astype(np.float32)
            seq_len = arr.shape[2]
            half = arr.shape[3] // 2
            pos = np.arange(offset, offset + seq_len, dtype=np.float32)[:, None]
            freqs = np.power(10000.0, -np.arange(half, dtype=np.float32) / max(1, half))[None, :]
            angles = pos * freqs
            cos = np.cos(angles)[None, None, :, :]
            sin = np.sin(angles)[None, None, :, :]
            x1, x2 = arr[..., :half], arr[..., half:]
            out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
            return _FakeMlxArray(out.astype(np.float32))

    class FakeDecoderLayer:
        def __init__(self, args: FakeTextModelArgs, layer_idx: int) -> None:
            self.layer_idx = layer_idx
            self.is_linear = args.layer_types[layer_idx] == "linear_attention"
            self.self_attn = None if self.is_linear else FakeQwen3NextAttention(args, layer_idx)
            rng = np.random.default_rng(500 + layer_idx)
            self._wv = rng.standard_normal((args.hidden_size, args.hidden_size)).astype(np.float32) * 0.05

        def input_layernorm(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return x

        def __call__(self, x: _FakeMlxArray, mask: Any = None, cache: Any = None) -> _FakeMlxArray:
            seq_len = int(x.shape[1])
            cache_offset = int(getattr(cache, "offset", 0)) if cache is not None else 0
            call_log.append((self.layer_idx, self.is_linear, mask))
            state["layer_calls"].append((self.layer_idx, seq_len, cache_offset))
            if self.is_linear and mask is not None:
                raise TypeError(f"GatedDeltaNet does not accept non-None mask {mask!r}")
            if not self.is_linear and seq_len > 1 and mask != "causal":
                raise AssertionError(f"Full-attention layer {self.layer_idx} expected causal mask, got {mask!r}")
            if self.is_linear:
                arr = x._arr.astype(np.float32)
                prev = (
                    cache.cache[0]._arr.astype(np.float32)
                    if (cache is not None and cache.cache[0] is not None)
                    else np.zeros((arr.shape[0], arr.shape[2]), dtype=np.float32)
                )
                out = np.empty_like(arr)
                decay = np.float32(0.85)
                bias = np.float32(0.01 * (self.layer_idx + 1))
                for t in range(seq_len):
                    prev = decay * prev + np.float32(0.15) * arr[:, t, :]
                    out[:, t, :] = arr[:, t, :] + np.float32(0.1) * prev + bias
                if cache is not None:
                    cache.cache[0] = _FakeMlxArray(prev)
                return _FakeMlxArray(out)
            else:
                attn = self.self_attn
                assert attn is not None
                batch = int(x.shape[0])
                q_and_g = attn.q_proj(x).reshape(batch, seq_len, attn.num_attention_heads, -1)
                q_raw, _ = mx_mod.split(q_and_g, 2, axis=-1)
                q = attn.rope(attn.q_norm(q_raw).transpose(0, 2, 1, 3), offset=cache_offset)
                k = attn.rope(
                    attn.k_norm(
                        attn.k_proj(x).reshape(batch, seq_len, attn.num_key_value_heads, attn.head_dim)
                    ).transpose(0, 2, 1, 3),
                    offset=cache_offset,
                )
                v = _FakeMlxArray(
                    (x._arr @ self._wv).reshape(batch, seq_len, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                )
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                n_rep = attn.num_attention_heads // attn.num_key_value_heads
                k_rep = np.repeat(k._arr, n_rep, axis=1)
                v_rep = np.repeat(v._arr, n_rep, axis=1)
                scores = np.matmul(q._arr, k_rep.transpose(0, 1, 3, 2)) * attn.scale
                q_pos = np.arange(cache_offset, cache_offset + seq_len)[:, None]
                k_pos = np.arange(k_rep.shape[2])[None, :]
                scores = np.where(k_pos > q_pos, -1e9, scores)
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                ctx = np.matmul(probs, v_rep).transpose(0, 2, 1, 3)
                ctx_flat = ctx.mean(axis=2, keepdims=False) if ctx.shape[-1] == x.shape[-1] else x._arr * 0.0
                return _FakeMlxArray(
                    x._arr + np.float32(0.05) * ctx_flat + np.float32(0.01 * (self.layer_idx + 1))
                )

    class FakeQwen3_5TextModel:
        def __init__(self, args: FakeTextModelArgs) -> None:
            assert isinstance(args, FakeTextModelArgs)
            self.args = args
            rng = np.random.default_rng(42)
            self._emb = rng.standard_normal((args.vocab_size, args.hidden_size)).astype(np.float32)
            self.layers = [FakeDecoderLayer(args, i) for i in range(args.num_hidden_layers)]

        def embed_tokens(self, tokens: _FakeMlxArray) -> _FakeMlxArray:
            return _FakeMlxArray(self._emb[tokens._arr])

        def parameters(self) -> dict[str, Any]:
            layers_params = []
            for layer in self.layers:
                if layer.is_linear:
                    layers_params.append(
                        {
                            "input_layernorm": {"weight": _FakeMlxArray(np.zeros(self.args.hidden_size))},
                            "linear_attn": {
                                "conv1d": {"weight": _FakeMlxArray(np.zeros((self.args.hidden_size, 4, 1)))},
                                "norm": {"weight": _FakeMlxArray(np.ones(self.args.hidden_size))},
                                "A_log": _FakeMlxArray(np.zeros(self.args.hidden_size, np.float32)),
                            },
                        }
                    )
                else:
                    layers_params.append(
                        {
                            "input_layernorm": {"weight": _FakeMlxArray(np.zeros(self.args.hidden_size))},
                            "self_attn": {
                                "q_norm": {"weight": _FakeMlxArray(np.zeros(self.args.head_dim))},
                                "k_norm": {"weight": _FakeMlxArray(np.zeros(self.args.head_dim))},
                            },
                        }
                    )
            return {
                "embed_tokens": {"weight": _FakeMlxArray(np.zeros((self.args.vocab_size, self.args.hidden_size)))},
                "layers": layers_params,
                "norm": {"weight": _FakeMlxArray(np.zeros(self.args.hidden_size))},
            }

        def load_weights(self, weights: list[tuple[str, Any]], strict: bool = True) -> None:
            assert strict is False
            state["loaded_weights"] = dict(weights)

    cfg_mod = types.ModuleType("mlx_lm.models.qwen3_5.config")
    cfg_mod.TextModelArgs = FakeTextModelArgs

    model_mod = types.ModuleType("mlx_lm.models.qwen3_5.model")
    model_mod.Qwen3_5TextModel = FakeQwen3_5TextModel

    q35_pkg = types.ModuleType("mlx_lm.models.qwen3_5")
    # Match upstream: __init__.py does NOT export Qwen3_5TextModel or TextModelArgs.
    q35_pkg.Model = object
    q35_pkg.ModelArgs = object

    for name, mod in [
        ("mlx", mlx_pkg),
        ("mlx.core", mx_mod),
        ("mlx.nn", nn_mod),
        ("mlx_lm", types.ModuleType("mlx_lm")),
        ("mlx_lm.layers", types.ModuleType("mlx_lm.layers")),
        ("mlx_lm.layers.attention", attn_mod),
        ("mlx_lm.layers.recurrent", rec_mod),
        ("mlx_lm.models", types.ModuleType("mlx_lm.models")),
        ("mlx_lm.models.cache", cache_mod),
        ("mlx_lm.models.qwen3_5", q35_pkg),
        ("mlx_lm.models.qwen3_5.config", cfg_mod),
        ("mlx_lm.models.qwen3_5.model", model_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    return state


def _make_local_checkpoint(tmp_path: Path, num_layers: int = 12) -> tuple[Path, dict[str, _FakeMlxArray]]:
    hidden_size = 8
    head_dim = 4
    vocab_size = 64
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 24,
            "layer_types": layer_types,
            "hidden_size": hidden_size,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
        },
        "vision_config": {"depth": 12},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").write_bytes(b"fake")

    weights: dict[str, _FakeMlxArray] = {
        "model.language_model.embed_tokens.weight": _FakeMlxArray(np.ones((vocab_size, hidden_size), np.float32)),
        "model.language_model.norm.weight": _FakeMlxArray(np.zeros(hidden_size, np.float32)),
        "vision_tower.blocks.0.weight": _FakeMlxArray(np.ones((2, 2), np.float32)),
        "mtp.layers.0.weight": _FakeMlxArray(np.ones((2, 2), np.float32)),
        "lm_head.weight": _FakeMlxArray(np.ones((vocab_size, hidden_size), np.float32)),
    }
    for idx in range(num_layers + 2):
        if layer_types[idx] == "linear_attention":
            weights[f"model.language_model.layers.{idx}.input_layernorm.weight"] = _FakeMlxArray(
                np.zeros(hidden_size, np.float32)
            )
            weights[f"model.language_model.layers.{idx}.linear_attn.conv1d.weight"] = _FakeMlxArray(
                np.arange(hidden_size * 4, dtype=np.float32).reshape(hidden_size, 1, 4)
            )
            weights[f"model.language_model.layers.{idx}.linear_attn.norm.weight"] = _FakeMlxArray(
                np.full(hidden_size, 2.0, np.float32)
            )
            weights[f"model.language_model.layers.{idx}.linear_attn.A_log"] = _FakeMlxArray(
                np.full(hidden_size, -1.5, np.float32)
            )
        else:
            weights[f"model.language_model.layers.{idx}.input_layernorm.weight"] = _FakeMlxArray(
                np.zeros(hidden_size, np.float32)
            )
            weights[f"model.language_model.layers.{idx}.self_attn.q_norm.weight"] = _FakeMlxArray(
                np.full(head_dim, 0.25, np.float32)
            )
            weights[f"model.language_model.layers.{idx}.self_attn.k_norm.weight"] = _FakeMlxArray(
                np.full(head_dim, -0.5, np.float32)
            )
    return tmp_path, weights


def test_mlx_backend_end_to_end_forward_capture_and_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    call_log: list[tuple[int, bool, Any]] = []
    fake_state = _install_fake_mlx_stack(monkeypatch, ckpt_weights, call_log)

    import huggingface_hub
    import transformers

    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not download for local dir")),
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: _FakeTokenizer())

    backend = MlxQwen35Backend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        quantization="fp16",
        local_files_only=True,
    )

    assert fake_state["text_args_cfg"]["num_hidden_layers"] == 12
    assert "vision_config" not in fake_state["text_args_cfg"]
    loaded = fake_state["loaded_weights"]
    assert loaded["layers.0.linear_attn.conv1d.weight"].shape == (8, 4, 1)
    assert np.asarray(loaded["layers.0.linear_attn.A_log"]).dtype == np.float32
    np.testing.assert_allclose(
        np.asarray(loaded["layers.0.linear_attn.A_log"]), np.full(8, -1.5, dtype=np.float32)
    )
    assert np.asarray(loaded["layers.0.input_layernorm.weight"]).dtype == np.float16
    np.testing.assert_allclose(np.asarray(loaded["layers.0.input_layernorm.weight"]), np.ones(8, dtype=np.float16))
    np.testing.assert_allclose(
        np.asarray(loaded["layers.0.linear_attn.norm.weight"]), np.full(8, 2.0, dtype=np.float16)
    )
    np.testing.assert_allclose(
        np.asarray(loaded["layers.3.self_attn.q_norm.weight"]), np.full(4, 1.25, dtype=np.float16)
    )
    assert backend.load_stats.loaded_layers == 12
    assert backend.load_stats.skipped_visual == 1
    assert backend.load_stats.skipped_mtp == 1
    assert backend.load_stats.skipped_upper_layers == 8
    assert backend.load_stats.skipped_other == 2

    profile = DEPTH_PROFILES[Depth.LOW]
    input_ids = [5, 7, 9, 11, 13, 15]
    cue_positions = [3, 5]
    captured = backend._run_layers_and_capture(input_ids, cue_positions, profile)

    assert set(captured) == {3, 7, 11}
    assert [idx for idx, _, _ in call_log] == list(range(11))
    for idx, is_linear, mask in call_log:
        if is_linear:
            assert mask is None, f"linear layer {idx} must receive mask=None"
        else:
            assert mask == "causal", f"full-attention layer {idx} must receive causal mask"

    for layer_idx, logits in captured.items():
        assert logits.shape == (4, len(cue_positions), len(input_ids))
        assert np.all(np.isfinite(logits[:, 0, :4]))
        assert np.all(np.isneginf(logits[:, 0, 4:]))
        assert np.all(np.isfinite(logits[:, 1, :]))

    h3 = backend.model.embed_tokens(backend._mx.array([input_ids], dtype=backend._mx.int32))
    for i in range(3):
        h3 = backend.model.layers[i](h3, mask=None, cache=None)
    attn3 = backend.model.layers[3].self_attn
    q_and_g = (h3._arr @ attn3._wq).reshape(1, len(input_ids), 4, 8)
    q_raw = attn3.rope(_FakeMlxArray(np.split(q_and_g, 2, axis=-1)[0].transpose(0, 2, 1, 3)), offset=0)._arr
    k_raw = attn3.rope(
        _FakeMlxArray((h3._arr @ attn3._wk).reshape(1, len(input_ids), 2, 4).transpose(0, 2, 1, 3)), offset=0
    )._arr
    k_rep = np.repeat(k_raw, 2, axis=1)
    expected_l3 = np.matmul(q_raw[:, :, cue_positions, :], k_rep.transpose(0, 1, 3, 2)) * attn3.scale
    expected_l3[:, :, 0, 4:] = -np.inf
    np.testing.assert_allclose(captured[3], expected_l3[0], atol=1e-5)
    call_log.clear()
    lines = ["alpha = 1", "beta = 2", "gamma = 3"]
    resp, per_head = backend.score_prompt_detailed(
        lines=lines,
        queries=["where is beta?"],
        profile=profile,
        pooling=LinePooling.TOP_K_MEAN,
        top_k=2,
        subtract_neutral=True,
        include_per_head=True,
    )
    assert resp.backend == "mlx"
    assert resp.layers_run == 12
    assert resp.read_layers == [3, 7, 11]
    assert len(resp.scores) == 1
    assert len(resp.scores[0]) == 3
    assert all(math.isfinite(s) for s in resp.scores[0])
    assert per_head is not None
    assert len(per_head) == 1
    assert per_head[0].shape == (3, 4, 3)


def test_mlx_backend_rejects_unexpected_or_missing_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    ckpt_weights["model.language_model.layers.0.bogus.weight"] = _FakeMlxArray(np.ones(4, np.float32))
    _install_fake_mlx_stack(monkeypatch, ckpt_weights, [])

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: _FakeTokenizer())

    with pytest.raises(RuntimeError, match="Unexpected keys"):
        MlxQwen35Backend(model_id=str(snap_dir), max_depth=Depth.LOW)

    ckpt_weights.pop("model.language_model.layers.0.bogus.weight")
    ckpt_weights.pop("model.language_model.layers.3.self_attn.q_norm.weight")
    with pytest.raises(RuntimeError, match="Missing required keys"):
        MlxQwen35Backend(model_id=str(snap_dir), max_depth=Depth.LOW)


def test_mlx_truncate_config_yarn_scaling_across_families() -> None:
    raw_q35 = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 24,
            "max_position_embeddings": 262_144,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000.0},
        },
        "vision_config": {"depth": 12},
    }
    t35 = truncate_mlx_text_config(raw_q35, stop_layer=12, context_length=1_048_576)
    assert t35["max_position_embeddings"] == 1_048_576
    assert t35["rope_parameters"]["rope_type"] == "yarn"
    assert t35["rope_parameters"]["factor"] == pytest.approx(4.0)
    assert t35["rope_parameters"]["original_max_position_embeddings"] == 262_144

    raw_q2 = {"model_type": "qwen2", "num_hidden_layers": 28, "max_position_embeddings": 32_768}
    t2 = truncate_mlx_text_config(raw_q2, stop_layer=14, context_length=1_010_000)
    assert t2["num_hidden_layers"] == 14
    assert t2["max_position_embeddings"] == 1_010_000
    assert t2["rope_scaling"]["rope_type"] == "yarn"
    assert t2["rope_scaling"]["factor"] == pytest.approx(1_010_000 / 32_768)

    raw_q3 = {"model_type": "qwen3", "num_hidden_layers": 36, "max_position_embeddings": 40_960}
    t3 = truncate_mlx_text_config(raw_q3, stop_layer=18, context_length=1_048_576)
    assert t3["num_hidden_layers"] == 18
    assert t3["rope_scaling"]["rope_type"] == "yarn"
    assert t3["rope_scaling"]["factor"] == pytest.approx(1_048_576 / 40_960)


def test_mlx_backend_index_shard_selection_and_unsupported_arch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    weight_map = {}
    for key in ckpt_weights:
        if "layers.12." in key or "layers.13." in key or key == "lm_head.weight":
            weight_map[key] = "model-00002-of-00002.safetensors"
        else:
            weight_map[key] = "model-00001-of-00002.safetensors"
    (snap_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (snap_dir / "model-00001-of-00002.safetensors").write_bytes(b"fake")
    (snap_dir / "model.safetensors").unlink()

    _install_fake_mlx_stack(monkeypatch, ckpt_weights, [])
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTokenizer())
    backend = MlxQwen35Backend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        context_length=1_048_576,
        local_files_only=True,
    )
    assert backend.context_length == 1_048_576
    assert backend.load_stats.loaded_shards == 1
    assert backend.load_stats.total_shards == 2
    assert backend.profile_for_depth(Depth.LOW).stop_layer == 12

    q2_dir = tmp_path / "qwen2_local"
    q2_dir.mkdir()
    (q2_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 28}))
    with pytest.raises(ValueError, match="qwen2"):
        MlxQwen35Backend(model_id=str(q2_dir), max_depth=Depth.LOW)


def test_mlx_backend_context_length_overflow_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    cfg_path = snap_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["text_config"]["max_position_embeddings"] = 24
    cfg_path.write_text(json.dumps(cfg))

    _install_fake_mlx_stack(monkeypatch, ckpt_weights, [])
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTokenizer())
    backend = MlxQwen35Backend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        local_files_only=True,
    )
    assert backend.context_length == 24
    profile = backend.profile_for_depth(Depth.LOW)
    with pytest.raises(ValueError, match="--context-length"):
        backend.score_prompt_detailed(
            lines=["alpha beta gamma delta epsilon zeta eta theta"] * 4,
            queries=["find the target line"],
            profile=profile,
            subtract_neutral=True,
        )


def test_mlx_chunked_prefix_prefill_and_cache_reuse_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spotlight_mini.prompt import encode_document_prefix

    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    call_log: list[tuple[int, bool, Any]] = []
    fake_state = _install_fake_mlx_stack(monkeypatch, ckpt_weights, call_log)

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTokenizer())

    backend_chunked = MlxQwen35Backend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        local_files_only=True,
        prefill_chunk_size=7,
    )
    profile = backend_chunked.profile_for_depth(Depth.LOW)
    lines = [
        "def authenticate_user(token, secret):",
        "    return verify_hmac_signature(token, secret)",
        "def render_csv(rows):",
        "    return ','.join(rows)",
        "def retry_with_backoff(attempt):",
        "    return min(60, 2 ** attempt)",
    ]
    queries = ["hmac signature auth", "retry backoff policy"]

    fake_state["layer_calls"].clear()
    prefix_ids, _ = encode_document_prefix(backend_chunked.tokenizer, lines)
    assert len(prefix_ids) > 7

    prefix_cache, prefix_last_k = backend_chunked._prefill_prefix(prefix_ids, profile)
    assert fake_state["layer_calls"], "expected prefill calls"
    assert all(seq_len <= 7 for _, seq_len, _ in fake_state["layer_calls"])
    assert max(offset for _, _, offset in fake_state["layer_calls"]) > 0
    assert prefix_last_k[11].shape[2] == len(prefix_ids)

    before_l3_offset = prefix_cache[3].offset
    before_l3_keys = np.array(prefix_cache[3].keys._arr, copy=True)
    before_l0_ssm = np.array(prefix_cache[0].cache[0]._arr, copy=True)

    resp_cached, ph_cached = backend_chunked.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=True,
    )
    resp_uncached, ph_uncached = backend_chunked.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=False,
    )
    for q_idx in range(len(queries)):
        max_diff = max(abs(a - b) for a, b in zip(resp_cached.scores[q_idx], resp_uncached.scores[q_idx]))
        assert max_diff < 1e-4, f"MLX chunked cache vs uncached diverged by {max_diff}"
        assert ph_cached is not None and ph_uncached is not None
        assert float(np.max(np.abs(ph_cached[q_idx] - ph_uncached[q_idx]))) < 1e-4

    _ = backend_chunked._run_suffix_with_cache(
        [10, 11, 12], [1, 2], len(prefix_ids), prefix_cache, prefix_last_k, profile, copy_cache=True
    )
    _ = backend_chunked._run_suffix_with_cache(
        [13, 14, 15, 16], [2, 3], len(prefix_ids), prefix_cache, prefix_last_k, profile, copy_cache=True
    )
    assert prefix_cache[3].offset == before_l3_offset
    np.testing.assert_array_equal(prefix_cache[3].keys._arr, before_l3_keys)
    np.testing.assert_array_equal(prefix_cache[0].cache[0]._arr, before_l0_ssm)


def test_mlx_empty_prefix_skips_prefix_cache_without_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers
    import spotlight_mini.backends.mlx_backend as mlx_mod
    from spotlight_mini.prompt import TokenLineMap

    snap_dir, ckpt_weights = _make_local_checkpoint(tmp_path, num_layers=12)
    _install_fake_mlx_stack(monkeypatch, ckpt_weights, [])
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTokenizer())

    backend = MlxQwen35Backend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        local_files_only=True,
    )
    profile = backend.profile_for_depth(Depth.LOW)

    monkeypatch.setattr(
        mlx_mod,
        "encode_document_prefix",
        lambda *_a, **_kw: ([], TokenLineMap(token_to_line=[], doc_token_end=0, num_lines=0)),
    )

    prefill_called = False

    def fail_prefill(*_a: Any, **_kw: Any) -> Any:
        nonlocal prefill_called
        prefill_called = True
        raise AssertionError("_prefill_prefix must not be called when prefix_len == 0")

    monkeypatch.setattr(backend, "_prefill_prefix", fail_prefill)

    resp, _ = backend.score_prompt_detailed(
        lines=[],
        queries=["first query", "second query"],
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=True,
    )
    assert not prefill_called, "_prefill_prefix should not run for empty prefix"
    assert resp.scores == [[], []]

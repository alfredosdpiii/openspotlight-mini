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
        arr = data._arr if isinstance(data, _FakeMlxArray) else np.asarray(data, dtype=dtype)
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
    state: dict[str, Any] = {"loaded_weights": None, "quantized": None, "text_args_cfg": None}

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

        def rope(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return x

    class FakeDecoderLayer:
        def __init__(self, args: FakeTextModelArgs, layer_idx: int) -> None:
            self.layer_idx = layer_idx
            self.is_linear = args.layer_types[layer_idx] == "linear_attention"
            self.self_attn = None if self.is_linear else FakeQwen3NextAttention(args, layer_idx)

        def input_layernorm(self, x: _FakeMlxArray) -> _FakeMlxArray:
            return x

        def __call__(self, x: _FakeMlxArray, mask: Any = None, cache: Any = None) -> _FakeMlxArray:
            call_log.append((self.layer_idx, self.is_linear, mask))
            if self.is_linear and mask is not None:
                raise TypeError(f"GatedDeltaNet does not accept non-None mask {mask!r}")
            if not self.is_linear and mask != "causal":
                raise AssertionError(f"Full-attention layer {self.layer_idx} expected causal mask, got {mask!r}")
            return _FakeMlxArray(x._arr + np.float32(0.01 * (self.layer_idx + 1)))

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

    h3 = backend.model.embed_tokens(backend._mx.array([input_ids], dtype=backend._mx.int32))._arr
    for i in range(3):
        h3 = h3 + np.float32(0.01 * (i + 1))
    attn3 = backend.model.layers[3].self_attn
    q_and_g = (h3 @ attn3._wq).reshape(1, len(input_ids), 4, 8)
    q_raw = np.split(q_and_g, 2, axis=-1)[0].transpose(0, 2, 1, 3)
    k_raw = (h3 @ attn3._wk).reshape(1, len(input_ids), 2, 4).transpose(0, 2, 1, 3)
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

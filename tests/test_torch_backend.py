from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from spotlight_mini.backends import select_backend_name
from spotlight_mini.backends.torch_backend import (
    TorchQwen35Backend,
    filter_torch_weight_keys,
    should_keep_torch_weight_key,
    strip_text_model_prefix,
    truncate_torch_text_config,
)
from spotlight_mini.types import Depth, DepthProfile, LinePooling


class CharOffsetTokenizer:
    """Deterministic ASCII tokenizer with exact offset_mapping and BOS token 1."""

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = True,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(1)
            offsets.append((0, 0))
        idx = 0
        n = len(text)
        while idx < n:
            end = min(n, idx + 3)
            chunk = text[idx:end]
            tok_id = 2 + (sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % 250)
            ids.append(tok_id)
            offsets.append((idx, end))
            idx = end
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _tiny_config(num_layers: int = 8) -> Qwen3_5TextConfig:
    pattern = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    layer_types = [pattern[i % 4] for i in range(num_layers)]
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        layer_types=layer_types,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def test_torch_weight_key_filtering_and_prefix_stripping() -> None:
    keys = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.11.self_attn.q_proj.weight",
        "model.language_model.layers.12.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.23.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "lm_head.weight",
    ]
    kept, skipped = filter_torch_weight_keys(keys, stop_layer=12)
    assert kept == [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.11.self_attn.q_proj.weight",
    ]
    assert len(skipped) == 6
    assert not should_keep_torch_weight_key("model.visual.embed_tokens.weight", 12)
    assert strip_text_model_prefix("model.language_model.embed_tokens.weight") == "embed_tokens.weight"
    assert strip_text_model_prefix("model.language_model.layers.3.self_attn.q_proj.weight") == (
        "layers.3.self_attn.q_proj.weight"
    )


def test_truncate_torch_text_config() -> None:
    raw = {
        "model_type": "qwen3_5",
        "vision_config": {"depth": 24},
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 24,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        },
    }
    cfg = truncate_torch_text_config(raw, stop_layer=12)
    assert cfg.num_hidden_layers == 12
    assert len(cfg.layer_types) == 12
    assert cfg.layer_types[3] == "full_attention"
    assert cfg.layer_types[11] == "full_attention"
    assert cfg._attn_implementation == "sdpa"


def test_synthetic_early_exit_no_nxn_and_gqa_shape() -> None:
    torch.manual_seed(42)
    model = Qwen3_5TextModel(_tiny_config(num_layers=8)).eval()
    backend = TorchQwen35Backend.from_model(model, CharOffsetTokenizer())

    # Poison upper layers 4..7 so any execution past stop_layer=4 fails immediately.
    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Layer past profile.stop_layer must never execute")

    handles = [model.layers[idx].register_forward_pre_hook(_forbidden) for idx in range(4, 8)]
    try:
        profile = DepthProfile(depth=Depth.LOW, stop_layer=4, read_layers=(3,))
        lines = [f"line_{i}: some sample content value={i}" for i in range(10)]
        resp, per_head = backend.score_prompt_detailed(
            lines=lines,
            queries=["sample content value"],
            profile=profile,
            pooling=LinePooling.TOP_K_MEAN,
            top_k=3,
            include_per_head=True,
        )
        assert backend.last_layers_executed == 4
        assert resp.layers_run == 4
        assert resp.read_layers == [3]
        assert len(resp.scores) == 1
        assert len(resp.scores[0]) == len(lines)
        assert all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in resp.scores[0])
        assert per_head is not None
        # 1 read layer, 4 GQA-expanded query heads (from 2 KV heads), 10 lines
        assert per_head[0].shape == (1, 4, len(lines))

        # Verify captured logits are strictly O(H * C * N), never N x N, and causally masked
        captured = backend._run_full_and_capture(
            input_ids=[1] + [10 + (i % 50) for i in range(40)],
            cue_positions=[35, 36, 37, 38],
            profile=profile,
        )
        logits = captured[3]
        assert logits.shape == (4, 4, 41)
        assert np.all(np.isneginf(logits[:, 0, 36:]))
        assert np.all(np.isfinite(logits[:, 0, :36]))
    finally:
        for h in handles:
            h.remove()


def test_multi_query_prefix_cache_equivalence() -> None:
    torch.manual_seed(7)
    model = Qwen3_5TextModel(_tiny_config(num_layers=8)).eval()
    backend = TorchQwen35Backend.from_model(model, CharOffsetTokenizer())
    profile = DepthProfile(depth=Depth.LOW, stop_layer=8, read_layers=(3, 7))
    lines = [
        "def authenticate(user, token):",
        "    return hmac_check(user, token)",
        "def render_report(items):",
        "    return len(items)",
        "def retry_backoff(attempt):",
        "    return 1 << attempt",
    ]
    queries = ["authentication token check", "exponential retry delay"]

    resp_cached, ph_cached = backend.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=True,
    )
    resp_uncached, ph_uncached = backend.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=False,
    )

    assert len(resp_cached.scores) == 2
    for q_idx in range(2):
        max_diff = max(abs(a - b) for a, b in zip(resp_cached.scores[q_idx], resp_uncached.scores[q_idx]))
        assert max_diff < 1e-4, f"Cached vs uncached diverged by {max_diff}"
        assert ph_cached is not None and ph_uncached is not None
        assert float(np.max(np.abs(ph_cached[q_idx] - ph_uncached[q_idx]))) < 1e-4


def test_selective_safetensors_loading_skips_visual_mtp_and_upper_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    # Build a synthetic 16-layer config and save as a single safetensors file with visual/mtp weights
    full_cfg = _tiny_config(num_layers=16)
    full_model = Qwen3_5TextModel(full_cfg).eval()

    raw_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "vision_config": {"depth": 4},
        "text_config": full_cfg.to_dict(),
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))

    tensors: dict[str, torch.Tensor] = {}
    for k, v in full_model.state_dict().items():
        tensors[f"model.language_model.{k}"] = v.detach().cpu().contiguous()
    # Add dummy visual, mtp, and lm_head tensors that MUST be skipped
    tensors["model.visual.blocks.0.attn.weight"] = torch.zeros((4, 4))
    tensors["model.visual.merger.proj.weight"] = torch.zeros((4, 4))
    tensors["mtp.layers.0.mlp.weight"] = torch.zeros((4, 4))
    tensors["lm_head.weight"] = torch.zeros((256, 64))
    save_file(tensors, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(
        "spotlight_mini.backends.torch_backend.AutoTokenizer.from_pretrained",
        lambda *_a, **_kw: CharOffsetTokenizer(),
    )

    backend = TorchQwen35Backend(
        model_id=str(tmp_path),
        max_depth=Depth.LOW,  # loads 12 layers, skips layers 12..15 + visual + mtp + norm + lm_head
        device="cpu",
        dtype=torch.float32,
    )
    stats = backend.load_stats
    assert stats.loaded_layers == 12
    assert stats.skipped_visual == 2
    assert stats.skipped_mtp == 1
    assert stats.skipped_upper_layers > 0
    assert stats.skipped_other == 2  # norm.weight + lm_head.weight
    assert stats.loaded_params > 0

    with pytest.raises(ValueError, match="requires 16 layers"):
        backend.score_prompt(
            lines=["a", "b"],
            queries=["a"],
            profile=DepthProfile(depth=Depth.MED, stop_layer=16, read_layers=(3, 7, 11, 15)),
        )


def test_select_backend_name_validation() -> None:
    assert select_backend_name("torch") == "torch"
    assert select_backend_name("mlx") == "mlx"
    assert select_backend_name("auto") in ("torch", "mlx")
    with pytest.raises(ValueError):
        select_backend_name("invalid")

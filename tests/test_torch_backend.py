from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2RotaryEmbedding
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3RotaryEmbedding
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding
from transformers.models.qwen4.configuration_qwen4 import Qwen4TextConfig
from transformers.models.qwen4.modeling_qwen4 import Qwen4TextModel, Qwen4TextRotaryEmbedding
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding

import spotlight_mini.backends as backends_pkg
from spotlight_mini.backends import create_backend, select_backend_name
from spotlight_mini.backends.torch_backend import (
    TorchQwen35Backend,
    TorchSpotlightBackend,
    filter_torch_weight_keys,
    should_keep_torch_weight_key,
    strip_text_model_prefix,
    truncate_torch_text_config,
)
from spotlight_mini.types import Depth, DepthProfile, LinePooling, ModelArchitecture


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
        max_depth=Depth.MED,  # 16L hybrid MED loads 12 layers, skips 12..15 + visual + mtp + norm + lm_head
        device="cpu",
        dtype=torch.float32,
    )
    stats = backend.load_stats
    assert stats.loaded_layers == 12
    assert stats.loaded_shards == 1
    assert stats.total_shards == 1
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


def _tiny_qwen2_config(num_layers: int = 8, max_pos: int = 1024) -> Qwen2Config:
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_pos,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _tiny_qwen3_config(num_layers: int = 8, max_pos: int = 1024) -> Qwen3Config:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=max_pos,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def test_yarn_1m_rope_finiteness_and_zero_warnings_across_families() -> None:
    pos_1m = 1_009_999
    x = torch.zeros(1, 2, 64)

    raw_q35 = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 24,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 262_144,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
                "mrope_interleaved": True,
            },
        },
    }
    raw_q2 = {
        "model_type": "qwen2",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 28,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32_768,
        "rope_theta": 1_000_000.0,
    }
    raw_q3 = {
        "model_type": "qwen3",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 36,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 40_960,
        "rope_theta": 1_000_000.0,
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        c35 = truncate_torch_text_config(raw_q35, stop_layer=12, context_length=1_048_576)
        r35 = Qwen3_5TextRotaryEmbedding(config=c35)
        cos35, sin35 = r35(x, torch.tensor([[[0, pos_1m]]]).expand(3, 1, 2))
        assert torch.isfinite(cos35).all() and torch.isfinite(sin35).all()

        c2 = truncate_torch_text_config(raw_q2, stop_layer=14, context_length=1_010_000)
        r2 = Qwen2RotaryEmbedding(config=c2)
        cos2, sin2 = r2(x, torch.tensor([[0, pos_1m]]))
        assert torch.isfinite(cos2).all() and torch.isfinite(sin2).all()

        c3 = truncate_torch_text_config(raw_q3, stop_layer=18, context_length=1_048_576)
        r3 = Qwen3RotaryEmbedding(config=c3)
        cos3, sin3 = r3(x, torch.tensor([[0, pos_1m]]))
        assert torch.isfinite(cos3).all() and torch.isfinite(sin3).all()

    assert caught == [], f"Unexpected warnings during YaRN 1M config/RoPE init: {[str(w.message) for w in caught]}"


def test_remote_index_aware_partial_shard_download_qwen2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    full_cfg = _tiny_qwen2_config(num_layers=8, max_pos=1_010_000)
    full_model = Qwen2Model(full_cfg).eval()
    raw_cfg = full_cfg.to_dict()

    # Split 8 layers across 4 shards (2 layers per shard); LOW depth stop_layer=4 needs only shards 1 & 2.
    shard_tensors: dict[str, dict[str, torch.Tensor]] = {
        f"model-0000{i}-of-00004.safetensors": {} for i in range(1, 5)
    }
    weight_map: dict[str, str] = {}
    for k, v in full_model.state_dict().items():
        full_k = f"model.{k}"
        if k == "embed_tokens.weight":
            shard = "model-00001-of-00004.safetensors"
        elif k.startswith("layers."):
            layer_idx = int(k.split(".")[1])
            shard = f"model-0000{1 + layer_idx // 2}-of-00004.safetensors"
        else:
            shard = "model-00004-of-00004.safetensors"
        shard_tensors[shard][full_k] = v.detach().cpu().contiguous()
        weight_map[full_k] = shard
    weight_map["lm_head.weight"] = "model-00004-of-00004.safetensors"

    remote_meta_dir = tmp_path / "meta"
    remote_meta_dir.mkdir()
    cfg_file = remote_meta_dir / "config.json"
    idx_file = remote_meta_dir / "model.safetensors.index.json"
    cfg_file.write_text(json.dumps(raw_cfg))
    idx_file.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    snap_dir = tmp_path / "snapshot"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text(json.dumps(raw_cfg))
    (snap_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    # Write ONLY shards 1 & 2 into the snapshot directory so touching shard 3 or 4 would fail immediately.
    for needed in ("model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors"):
        save_file(shard_tensors[needed], str(snap_dir / needed))

    captured_allow_patterns: list[list[str]] = []

    import huggingface_hub

    def fake_hf_hub_download(repo_id: str, filename: str, **_kwargs: Any) -> str:
        assert repo_id == "fake-org/Qwen2.5-7B-Instruct-1M"
        if filename == "config.json":
            return str(cfg_file)
        if filename == "model.safetensors.index.json":
            return str(idx_file)
        raise FileNotFoundError(filename)

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        assert repo_id == "fake-org/Qwen2.5-7B-Instruct-1M"
        captured_allow_patterns.append(list(kwargs.get("allow_patterns") or []))
        return str(snap_dir)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        "spotlight_mini.backends.torch_backend.AutoTokenizer.from_pretrained",
        lambda *_a, **_kw: CharOffsetTokenizer(),
    )

    backend = TorchSpotlightBackend(
        model_id="fake-org/Qwen2.5-7B-Instruct-1M",
        max_depth=Depth.LOW,
        device="cpu",
        dtype=torch.float32,
    )
    assert TorchQwen35Backend is TorchSpotlightBackend
    assert backend.architecture == ModelArchitecture.QWEN2
    assert backend.context_length == 1_010_000
    assert backend.loaded_layers == 4
    assert backend.load_stats.loaded_shards == 2
    assert backend.load_stats.total_shards == 4
    assert len(captured_allow_patterns) == 1
    patterns = captured_allow_patterns[0]
    assert "model-00001-of-00004.safetensors" in patterns
    assert "model-00002-of-00004.safetensors" in patterns
    assert "model-00003-of-00004.safetensors" not in patterns
    assert "model-00004-of-00004.safetensors" not in patterns

    local_backend = TorchSpotlightBackend(
        model_id=str(snap_dir),
        max_depth=Depth.LOW,
        device="cpu",
        dtype=torch.float32,
    )
    assert local_backend.load_stats.loaded_shards == 2
    assert local_backend.load_stats.total_shards == 4


@pytest.mark.parametrize("arch", [ModelArchitecture.QWEN2, ModelArchitecture.QWEN3])
def test_qwen2_and_qwen3_early_exit_no_full_attn_and_prefix_cache_equivalence(arch: ModelArchitecture) -> None:
    torch.manual_seed(23)
    if arch == ModelArchitecture.QWEN2:
        model = Qwen2Model(_tiny_qwen2_config(num_layers=8)).eval()
    else:
        model = Qwen3Model(_tiny_qwen3_config(num_layers=8)).eval()

    backend = TorchSpotlightBackend.from_model(model, CharOffsetTokenizer())
    assert backend.architecture == arch
    profile = backend.profile_for_depth(Depth.LOW)
    assert profile.stop_layer == 4

    executed: list[int] = []
    handles = [
        layer.register_forward_hook(lambda _m, _inp, _out, idx=i: executed.append(idx))
        for i, layer in enumerate(model.layers)
    ]
    lines = [
        "def authenticate(user, token):",
        "    return hmac_check(user, token)",
        "def render_report(items):",
        "    return len(items)",
        "def retry_backoff(attempt):",
        "    return 1 << attempt",
    ]
    queries = ["authentication token check", "exponential retry delay"]

    try:
        resp_single, _ = backend.score_prompt_detailed(
            lines=lines,
            queries=[queries[0]],
            profile=profile,
            use_prefix_cache=False,
        )
        assert backend.last_layers_executed == profile.stop_layer
        assert resp_single.layers_run == profile.stop_layer
        assert executed == list(range(profile.stop_layer - 1))

        captured = backend._run_full_and_capture(
            input_ids=[1] + [10 + (i % 50) for i in range(40)],
            cue_positions=[35, 36, 37, 38],
            profile=profile,
        )
        logits = captured[profile.read_layers[-1]]
        assert logits.shape == (4, 4, 41)
        assert np.all(np.isneginf(logits[:, 0, 36:]))
        assert np.all(np.isfinite(logits[:, 0, :36]))
    finally:
        for h in handles:
            h.remove()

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
    for q_idx in range(len(queries)):
        max_diff = max(abs(a - b) for a, b in zip(resp_cached.scores[q_idx], resp_uncached.scores[q_idx]))
        assert max_diff < 1e-4, f"{arch.value} cached vs uncached diverged by {max_diff}"
        assert ph_cached is not None and ph_uncached is not None
        assert float(np.max(np.abs(ph_cached[q_idx] - ph_uncached[q_idx]))) < 1e-4


@pytest.mark.parametrize("arch", [ModelArchitecture.QWEN3_5_TEXT, ModelArchitecture.QWEN2])
def test_chunked_prefix_prefill_equivalence(arch: ModelArchitecture) -> None:
    torch.manual_seed(31)
    if arch == ModelArchitecture.QWEN3_5_TEXT:
        model = Qwen3_5TextModel(_tiny_config(num_layers=8)).eval()
        profile = DepthProfile(depth=Depth.LOW, stop_layer=8, read_layers=(3, 7))
    else:
        model = Qwen2Model(_tiny_qwen2_config(num_layers=8)).eval()
        profile = DepthProfile(depth=Depth.MED, stop_layer=6, read_layers=(2, 4, 5))

    tok = CharOffsetTokenizer()
    backend_chunked = TorchSpotlightBackend.from_model(model, tok, prefill_chunk_size=7)
    backend_single = TorchSpotlightBackend.from_model(model, tok, prefill_chunk_size=1024)

    lines = [
        "import hashlib",
        "def verify_jwt_signature(header, payload, secret):",
        "    return hmac_digest(header + payload, secret)",
        "def format_table(rows):",
        "    return '\n'.join(str(r) for r in rows)",
        "def schedule_retry(attempt, base_delay=2):",
        "    return min(60, base_delay ** attempt)",
    ]
    queries = ["jwt signature verification", "retry backoff delay"]

    resp_c, ph_c = backend_chunked.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=True,
    )
    resp_s, ph_s = backend_single.score_prompt_detailed(
        lines=lines,
        queries=queries,
        profile=profile,
        subtract_neutral=True,
        use_prefix_cache=True,
    )
    for q_idx in range(len(queries)):
        max_diff = max(abs(a - b) for a, b in zip(resp_c.scores[q_idx], resp_s.scores[q_idx]))
        assert max_diff < 1e-4, f"{arch.value} chunked(7) vs single(1024) diverged by {max_diff}"
        assert ph_c is not None and ph_s is not None
        assert float(np.max(np.abs(ph_c[q_idx] - ph_s[q_idx]))) < 1e-4

    # Single-query path must also match when prefix exceeds prefill_chunk_size.
    resp_c1, _ = backend_chunked.score_prompt_detailed(
        lines=lines, queries=[queries[0]], profile=profile, use_prefix_cache=True
    )
    resp_s1, _ = backend_single.score_prompt_detailed(
        lines=lines, queries=[queries[0]], profile=profile, use_prefix_cache=True
    )
    assert max(abs(a - b) for a, b in zip(resp_c1.scores[0], resp_s1.scores[0])) < 1e-4


def test_context_length_overflow_raises_clear_value_error() -> None:
    torch.manual_seed(41)
    model = Qwen2Model(_tiny_qwen2_config(num_layers=4, max_pos=24)).eval()
    backend = TorchSpotlightBackend.from_model(model, CharOffsetTokenizer())
    assert backend.context_length == 24
    lines = ["alpha beta gamma delta epsilon zeta eta theta"] * 4
    with pytest.raises(ValueError, match=r"--context-length"):
        backend.score_prompt(lines=lines, queries=["find alpha"], profile=backend.profile_for_depth(Depth.LOW))


def _tiny_qwen4_moe_config(
    num_layers: int = 8,
    ple_layer_ids: list[int] | None = None,
    split_ngram_parts: int = 4,
) -> Qwen4MoeTextConfig:
    pattern = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    layer_types = [pattern[i % 4] for i in range(num_layers)]
    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[2] if ple_layer_ids is None else ple_layer_ids,
        ple_embed_dim=32,
        eos_token_id=0,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=split_ngram_parts,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=256,
        indexer_compress_ratio=2,
        max_position_embeddings=1_048_576,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        layer_types=layer_types,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _tiny_qwen4_dense_config(num_layers: int = 8) -> Qwen4TextConfig:
    pattern = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    layer_types = [pattern[i % 4] for i in range(num_layers)]
    cfg = Qwen4TextConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=256,
        indexer_compress_ratio=2,
        max_position_embeddings=1_048_576,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        layer_types=layer_types,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def test_qwen4_moe_truncated_sharded_ngram_load_and_skip_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(51)
    full_cfg = _tiny_qwen4_moe_config(num_layers=8, ple_layer_ids=[2], split_ngram_parts=4)
    full_model = Qwen4MoeTextModel(full_cfg).eval()

    raw_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": full_cfg.to_dict(),
        "vision_config": {"depth": 12},
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))

    tensors: dict[str, torch.Tensor] = {}
    expected_ngram_weight: torch.Tensor | None = None
    for k, v in full_model.state_dict().items():
        if k.endswith("ngram_embedding.weight"):
            expected_ngram_weight = v.detach().cpu().clone()
            base = k[: -len(".weight")]
            chunks = torch.chunk(v.detach().cpu(), 4, dim=0)
            for idx, chunk in enumerate(chunks):
                tensors[f"model.language_model.{base}.shard_{idx}.weight"] = chunk.contiguous()
        else:
            tensors[f"model.language_model.{k}"] = v.detach().cpu().contiguous()

    tensors["model.visual.patch_embed.weight"] = torch.zeros(4, 4)
    tensors["mtp.layers.0.weight"] = torch.zeros(4, 4)
    tensors["lm_head.weight"] = torch.zeros(full_cfg.vocab_size, full_cfg.hidden_size)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(
        "spotlight_mini.backends.torch_backend.AutoTokenizer.from_pretrained",
        lambda *_a, **_kw: CharOffsetTokenizer(),
    )

    backend = TorchSpotlightBackend(
        model_id=str(tmp_path),
        max_depth=Depth.LOW,
        device="cpu",
        dtype=torch.float32,
        local_files_only=True,
    )
    assert backend.architecture == ModelArchitecture.QWEN4_MOE_TEXT
    assert backend.loaded_layers == 4
    assert backend.load_stats.loaded_layers == 4
    assert backend.load_stats.skipped_visual == 1
    assert backend.load_stats.skipped_mtp == 1
    assert backend.load_stats.skipped_upper_layers > 0
    assert backend.load_stats.skipped_other >= 4  # hyper_connection_mixer.* + lm_head

    loaded_ngram = backend.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    assert loaded_ngram.device.type == "cpu"
    assert expected_ngram_weight is not None
    torch.testing.assert_close(loaded_ngram, expected_ngram_weight)

    # Also verify truncate_torch_text_config drops ple_layer_ids above stop_layer.
    raw_cfg_upper_ple = json.loads(json.dumps(raw_cfg))
    raw_cfg_upper_ple["text_config"]["ple_layer_ids"] = [2, 6]
    trunc_cfg = truncate_torch_text_config(raw_cfg_upper_ple, stop_layer=4)
    assert trunc_cfg.ple_layer_ids == [2]


@pytest.mark.parametrize("arch", [ModelArchitecture.QWEN4_MOE_TEXT, ModelArchitecture.QWEN4_TEXT])
def test_qwen4_forward_early_exit_chunked_cache_and_1m_rope(
    arch: ModelArchitecture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(61)
    if arch == ModelArchitecture.QWEN4_MOE_TEXT:
        cfg = _tiny_qwen4_moe_config(num_layers=8, ple_layer_ids=[2], split_ngram_parts=4)
        model = Qwen4MoeTextModel(cfg).eval()
        rotary_cls = Qwen4MoeTextRotaryEmbedding
    else:
        cfg = _tiny_qwen4_dense_config(num_layers=8)
        model = Qwen4TextModel(cfg).eval()
        rotary_cls = Qwen4TextRotaryEmbedding

    # Truncated safetensors round-trip for dense Qwen4 too (proves hyper_connection_mixer skip).
    if arch == ModelArchitecture.QWEN4_TEXT:
        raw_cfg = {
            "architectures": ["Qwen4ForCausalLM"],
            "model_type": "qwen4",
            "text_config": cfg.to_dict(),
        }
        (tmp_path / "config.json").write_text(json.dumps(raw_cfg))
        tensors = {f"model.{k}": v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        tensors["lm_head.weight"] = torch.zeros(cfg.vocab_size, cfg.hidden_size)
        save_file(tensors, str(tmp_path / "model.safetensors"))
        monkeypatch.setattr(
            "spotlight_mini.backends.torch_backend.AutoTokenizer.from_pretrained",
            lambda *_a, **_kw: CharOffsetTokenizer(),
        )
        loaded_backend = TorchSpotlightBackend(
            model_id=str(tmp_path),
            max_depth=Depth.LOW,
            device="cpu",
            dtype=torch.float32,
            local_files_only=True,
        )
        assert loaded_backend.architecture == ModelArchitecture.QWEN4_TEXT
        assert loaded_backend.loaded_layers == 4

    tok = CharOffsetTokenizer()
    backend_chunked = TorchSpotlightBackend.from_model(model, tok, prefill_chunk_size=4)
    backend_single = TorchSpotlightBackend.from_model(model, tok, prefill_chunk_size=1024)
    profile = DepthProfile(depth=Depth.MAX, stop_layer=8, read_layers=(3, 7))

    lines = [
        "def verify_token(sig, key):",
        "    return hmac_compare(sig, key)",
        "def format_metrics(items):",
        "    return ', '.join(items)",
        "def retry_delay(n):",
        "    return min(30, 2 ** n)",
    ]
    queries = ["hmac signature compare", "retry backoff delay"]

    executed: list[int] = []

    def _make_hook(layer_idx: int) -> Any:
        def _hook(_mod: Any, _inp: Any) -> None:
            executed.append(layer_idx)

        return _hook

    handles = [layer.register_forward_pre_hook(_make_hook(idx)) for idx, layer in enumerate(model.layers)]
    try:
        resp_single_q, _ = backend_single.score_prompt_detailed(
            lines=lines, queries=[queries[0]], profile=profile, use_prefix_cache=False
        )
        assert backend_single.last_layers_executed == profile.stop_layer
        assert resp_single_q.layers_run == profile.stop_layer
        assert executed == list(range(profile.stop_layer - 1))

        captured = backend_single._run_full_and_capture(
            input_ids=[1] + [10 + (i % 50) for i in range(28)],
            cue_positions=[24, 25, 26, 27],
            profile=profile,
        )
        logits = captured[profile.read_layers[-1]]
        assert logits.shape == (4, 4, 29)
        assert np.all(np.isneginf(logits[:, 0, 25:]))
        assert np.all(np.isfinite(logits[:, 0, :25]))
    finally:
        for h in handles:
            h.remove()

    resp_c, ph_c = backend_chunked.score_prompt_detailed(
        lines=lines, queries=queries, profile=profile, subtract_neutral=True, use_prefix_cache=True
    )
    resp_s, ph_s = backend_single.score_prompt_detailed(
        lines=lines, queries=queries, profile=profile, subtract_neutral=True, use_prefix_cache=True
    )
    resp_u, ph_u = backend_single.score_prompt_detailed(
        lines=lines, queries=queries, profile=profile, subtract_neutral=True, use_prefix_cache=False
    )
    for q_idx in range(len(queries)):
        assert max(abs(a - b) for a, b in zip(resp_c.scores[q_idx], resp_s.scores[q_idx])) < 1e-4
        assert max(abs(a - b) for a, b in zip(resp_c.scores[q_idx], resp_u.scores[q_idx])) < 1e-4
        assert ph_c is not None and ph_s is not None and ph_u is not None
        assert float(np.max(np.abs(ph_c[q_idx] - ph_s[q_idx]))) < 1e-4
        assert float(np.max(np.abs(ph_c[q_idx] - ph_u[q_idx]))) < 1e-4

    # 1M RoPE finiteness at position 1,048,575.
    rotary: Any = rotary_cls(config=cfg)  # type: ignore[arg-type]
    pos = torch.tensor([1_048_575], dtype=torch.long).view(1, 1, 1).expand(3, 1, 1)
    cos, sin = rotary(torch.zeros(1, 1, cfg.hidden_size), pos)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()


def test_qwen4_ple_on_read_layer_executes_exactly_once() -> None:
    torch.manual_seed(71)
    cfg = _tiny_qwen4_moe_config(num_layers=8, ple_layer_ids=[2], split_ngram_parts=4)
    model = Qwen4MoeTextModel(cfg).eval()
    ple_calls: list[int] = []

    class _CountingPle(torch.nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self._idx = idx

        def forward(
            self,
            hidden_states: torch.Tensor,
            ple_input_ids: torch.Tensor | None,
            cache: Any,
            conv_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            ple_calls.append(self._idx)
            assert ple_input_ids is not None
            return torch.full_like(hidden_states, 0.01 * (self._idx + 1))

    model.layers[3].ple = _CountingPle(3)  # type: ignore[assignment]
    model.layers[7].ple = _CountingPle(7)  # type: ignore[assignment]
    backend_c = TorchSpotlightBackend.from_model(model, CharOffsetTokenizer(), prefill_chunk_size=4)
    backend_s = TorchSpotlightBackend.from_model(model, CharOffsetTokenizer(), prefill_chunk_size=1024)
    profile = DepthProfile(depth=Depth.MAX, stop_layer=8, read_layers=(3, 7))

    lines = ["line one alpha beta", "line two gamma delta", "line three epsilon zeta"]
    queries = ["alpha gamma"]
    resp_u, _ = backend_s.score_prompt_detailed(
        lines=lines, queries=queries, profile=profile, use_prefix_cache=False
    )
    assert ple_calls == [3, 7], f"PLE must run once per read layer, got {ple_calls}"
    resp_c, _ = backend_c.score_prompt_detailed(
        lines=lines, queries=queries, profile=profile, use_prefix_cache=True
    )
    assert max(abs(a - b) for a, b in zip(resp_c.scores[0], resp_u.scores[0])) < 1e-4


def test_select_backend_name_auto_is_model_aware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backends_pkg, "_mlx_available", lambda: True)

    dirs: dict[str, Path] = {}
    configs = {
        "qwen35": {
            "model_type": "qwen3_5",
            "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 24},
        },
        "qwen2": {"model_type": "qwen2", "num_hidden_layers": 28},
        "qwen3": {"model_type": "qwen3", "num_hidden_layers": 36},
        "qwen4_moe": {
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 40},
        },
        "qwen4_dense": {"model_type": "qwen4", "num_hidden_layers": 16},
    }
    for name, cfg in configs.items():
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg))
        dirs[name] = d

    assert select_backend_name("auto", model_id=str(dirs["qwen35"]), local_files_only=True) == "mlx"
    assert select_backend_name("auto", model_id=str(dirs["qwen2"]), local_files_only=True) == "torch"
    assert select_backend_name("auto", model_id=str(dirs["qwen3"]), local_files_only=True) == "torch"
    assert select_backend_name("auto", model_id=str(dirs["qwen4_moe"]), local_files_only=True) == "torch"
    assert select_backend_name("auto", model_id=str(dirs["qwen4_dense"]), local_files_only=True) == "torch"

    created: list[tuple[str, str]] = []

    class _StubTorch:
        def __init__(self, model_id: str, **_kw: Any) -> None:
            created.append(("torch", model_id))

    class _StubMlx:
        def __init__(self, model_id: str, **_kw: Any) -> None:
            created.append(("mlx", model_id))

    import spotlight_mini.backends.mlx_backend as mlx_mod
    import spotlight_mini.backends.torch_backend as torch_mod

    monkeypatch.setattr(torch_mod, "TorchSpotlightBackend", _StubTorch)
    monkeypatch.setattr(mlx_mod, "MlxQwen35Backend", _StubMlx)

    create_backend("auto", model_id=str(dirs["qwen4_moe"]), local_files_only=True)
    create_backend("auto", model_id=str(dirs["qwen2"]), local_files_only=True)
    create_backend("auto", model_id=str(dirs["qwen35"]), local_files_only=True)
    assert created == [
        ("torch", str(dirs["qwen4_moe"])),
        ("torch", str(dirs["qwen2"])),
        ("mlx", str(dirs["qwen35"])),
    ]

    # Explicit backend="mlx" must still route to MlxQwen35Backend (not silently switch to torch).
    created.clear()
    create_backend("mlx", model_id=str(dirs["qwen4_moe"]), local_files_only=True)
    assert created == [("mlx", str(dirs["qwen4_moe"]))]

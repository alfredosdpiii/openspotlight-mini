from __future__ import annotations

import math
import pytest

import spotlight_mini
from spotlight_mini.backends import TorchSpotlightBackend
from spotlight_mini.backends.torch_backend import should_keep_torch_weight_key
from spotlight_mini.types import (
    DEPTH_PROFILES,
    MODEL_PRESETS,
    ContextScalingConfig,
    Depth,
    Fold,
    Keep,
    LinePooling,
    ModelArchitecture,
    ModelLoadStats,
    ModelSpec,
    SpotlightRequest,
    TokenLineMap,
    build_depth_profiles,
    parse_model_spec,
    resolve_model_preset,
    select_required_safetensors_files,
)
from spotlight_mini.prompt import (
    NEUTRAL_QUERY,
    align_offsets_to_lines,
    build_document_prefix,
    build_query_suffix,
)
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    bm25_score_lines,
    build_fold_plan,
    estimate_line_tokens,
    head_tail_score_lines,
    normalize_scores,
    render_folded,
    roc_auc,
    softmax_and_mask_prefix,
    top_k_hit,
)


def test_depth_profiles_match_qwen35_2b_geometry() -> None:
    assert DEPTH_PROFILES[Depth.LOW].stop_layer == 12
    assert DEPTH_PROFILES[Depth.LOW].read_layers == (3, 7, 11)
    assert DEPTH_PROFILES[Depth.MED].stop_layer == 16
    assert DEPTH_PROFILES[Depth.MED].read_layers == (3, 7, 11, 15)
    assert DEPTH_PROFILES[Depth.HIGH].stop_layer == 20
    assert DEPTH_PROFILES[Depth.HIGH].read_layers == (3, 7, 11, 15, 19)
    assert DEPTH_PROFILES[Depth.MAX].stop_layer == 24
    assert DEPTH_PROFILES[Depth.MAX].read_layers == (3, 7, 11, 15, 19, 23)


def test_token_line_map_excludes_bos_framing_and_query_suffix() -> None:
    lines = ["alpha = 1", "beta = 2", "gamma = 3"]
    prefix, line_spans = build_document_prefix(lines)
    suffix = build_query_suffix("where is beta?")
    full_text = prefix + suffix

    header_end = line_spans[0][0]
    l0_s, l0_e = line_spans[0]
    l1_s, l1_e = line_spans[1]
    l2_s, l2_e = line_spans[2]

    offsets = [
        (0, 0),
        (0, header_end),
        (l0_s, l0_s + 5),
        (l0_s + 5, l0_e),
        (l0_e, l1_s),
        (l1_s, l1_e),
        (l1_e, l2_s + 5),  # newline + "gamma" -> overlaps line 2 only
        (l2_s + 5, l2_e),
        (l2_e, len(prefix)),
        (len(prefix), len(full_text)),
    ]
    doc_token_end = 9
    tmap = align_offsets_to_lines(offsets, line_spans, doc_token_end=doc_token_end, num_lines=len(lines))

    assert tmap.token_to_line == [None, None, 0, 0, None, 1, 2, 2, None, None]
    assert tmap.doc_token_end == doc_token_end
    assert tmap.num_lines == 3


def test_token_line_map_multiline_merged_token_uses_majority_overlap() -> None:
    lines = ["ab", "cdefgh"]
    _, line_spans = build_document_prefix(lines)
    l0_s, l0_e = line_spans[0]
    l1_s, l1_e = line_spans[1]
    # Single token spanning "b\ncdef" -> 1 char on line 0, 4 chars on line 1 => maps to line 1
    offsets = [(l0_s, l0_s + 1), (l0_s + 1, l1_s + 4), (l1_s + 4, l1_e)]
    tmap = align_offsets_to_lines(offsets, line_spans, doc_token_end=3, num_lines=2)
    assert tmap.token_to_line == [0, 1, 1]


def test_sink_stays_in_softmax_denominator_then_masked_out() -> None:
    tmap = TokenLineMap(token_to_line=[None, 0, 1, None], doc_token_end=3, num_lines=2)
    logits = [[[20.0, 2.0, 1.0, 0.0]]]
    probs = softmax_and_mask_prefix(logits, tmap)
    assert probs[0, 0, 0] == 0.0, "BOS sink token must be zeroed after softmax"
    assert probs[0, 0, 3] == 0.0, "suffix/framing token must be zeroed after softmax"
    assert 0.0 < probs[0, 0, 1] < 1e-5
    assert probs[0, 0, 1] > probs[0, 0, 2] > 0.0


def test_pooling_max_vs_top_k_mean_and_neutral_subtraction() -> None:
    tmap = TokenLineMap(token_to_line=[None, 0, 0, 0, 0, 1, 1, 1], doc_token_end=8, num_lines=2)
    attn = [[[[0.5, 0.30, 0.0, 0.0, 0.0, 0.15, 0.15, 0.15]]]]

    scores_max = aggregate_attention_to_lines(attn, tmap, pooling=LinePooling.MAX, top_k=3)
    assert scores_max[0] == pytest.approx(1.0)
    assert scores_max[1] == pytest.approx(0.5)

    scores_topk = aggregate_attention_to_lines(attn, tmap, pooling=LinePooling.TOP_K_MEAN, top_k=3)
    assert scores_topk[1] == pytest.approx(1.0)
    assert scores_topk[0] == pytest.approx(0.10 / 0.15)

    neutral = [[[[0.5, 0.30, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01]]]]
    scores_sub = aggregate_attention_to_lines(
        attn, tmap, pooling=LinePooling.MAX, top_k=3, neutral_attn=neutral
    )
    assert scores_sub[0] == pytest.approx(0.0)
    assert scores_sub[1] == pytest.approx(1.0)


def test_normalize_scores_edge_cases() -> None:
    assert normalize_scores([]) == []
    assert normalize_scores([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    assert normalize_scores([0.25]) == [1.0]
    out = normalize_scores([float("nan"), float("inf"), -1.0, 2.0, 4.0])
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in out)
    assert out[3] == pytest.approx(0.5)
    assert out[4] == pytest.approx(1.0)


def test_build_fold_plan_preserves_order_halo_and_budget() -> None:
    lines = [f"line {i}: some content here" for i in range(20)]
    scores = [0.05] * 20
    scores[10] = 1.0
    max_tokens = 40
    segments = build_fold_plan(lines, scores, max_tokens=max_tokens, halo=2)

    cursor = 0
    kept_tokens = 0
    kept_lines: set[int] = set()
    for seg in segments:
        assert seg.start_line == cursor
        assert seg.start_line < seg.end_line
        cursor = seg.end_line
        if isinstance(seg, Keep):
            for idx in range(seg.start_line, seg.end_line):
                kept_tokens += estimate_line_tokens(lines[idx])
                kept_lines.add(idx)
        else:
            assert isinstance(seg, Fold)
            assert seg.max_score == pytest.approx(max(scores[seg.start_line:seg.end_line]))

    assert cursor == len(lines)
    assert kept_tokens <= max_tokens
    assert 10 in kept_lines
    assert 9 in kept_lines and 11 in kept_lines

    rendered = render_folded(lines, segments)
    assert "... [folded lines " in rendered
    assert lines[10] in rendered


def test_baselines_and_metrics() -> None:
    lines = [
        "import os",
        "def helper(): return 1",
        "def retry_backoff(attempt): return min(60, 2 ** attempt)",
        "print('done')",
    ]
    bm25 = bm25_score_lines(lines, "retry backoff exponential")
    assert len(bm25) == len(lines)
    assert bm25[2] == pytest.approx(1.0)
    assert bm25[0] < bm25[2]

    ht = head_tail_score_lines(lines)
    assert len(ht) == len(lines)
    assert ht[0] >= ht[1]
    assert ht[-1] >= ht[2]

    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert top_k_hit([0, 0, 1, 0], [0.1, 0.2, 0.9, 0.3], k=1) == 1.0
    assert top_k_hit([0, 0, 1, 0], [0.9, 0.8, 0.1, 0.3], k=2) == 0.0
    assert isinstance(NEUTRAL_QUERY, str) and len(NEUTRAL_QUERY) > 0


def test_build_depth_profiles_hybrid_and_full_attention_geometries() -> None:
    p24 = build_depth_profiles(24, (3, 7, 11, 15, 19, 23))
    assert p24 == DEPTH_PROFILES

    p32 = build_depth_profiles(32, (3, 7, 11, 15, 19, 23, 27, 31))
    assert p32[Depth.LOW].stop_layer == 16
    assert p32[Depth.LOW].read_layers == (3, 7, 11, 15)
    assert p32[Depth.MED].stop_layer == 24
    assert p32[Depth.MED].read_layers == (3, 7, 11, 15, 19, 23)
    assert p32[Depth.HIGH].stop_layer == 28
    assert p32[Depth.HIGH].read_layers == (3, 7, 11, 15, 19, 23, 27)
    assert p32[Depth.MAX].stop_layer == 32
    assert p32[Depth.MAX].read_layers == (3, 7, 11, 15, 19, 23, 27, 31)

    for total_layers, expected_stops in [
        (28, (14, 19, 23, 28)),
        (48, (24, 32, 40, 48)),
        (36, (18, 24, 30, 36)),
    ]:
        profiles = build_depth_profiles(total_layers)
        stops = tuple(profiles[d].stop_layer for d in (Depth.LOW, Depth.MED, Depth.HIGH, Depth.MAX))
        assert stops == expected_stops
        for d in (Depth.LOW, Depth.MED, Depth.HIGH, Depth.MAX):
            prof = profiles[d]
            rl = prof.read_layers
            assert 3 <= len(rl) <= 6
            assert rl == tuple(sorted(set(rl)))
            assert rl[-1] == prof.stop_layer - 1
            assert rl[0] >= prof.stop_layer // 3

    p4 = build_depth_profiles(4)
    assert p4[Depth.LOW].read_layers == tuple(range(p4[Depth.LOW].stop_layer))
    assert p4[Depth.MAX].read_layers == (0, 1, 2, 3)

    with pytest.raises(ValueError):
        build_depth_profiles(0)
    with pytest.raises(ValueError):
        build_depth_profiles(8, ())


def test_resolve_model_preset_and_parse_model_spec() -> None:
    assert MODEL_PRESETS["qwen2.5-7b-1m"] == ("Qwen/Qwen2.5-7B-Instruct-1M", 1_010_000)
    assert resolve_model_preset("Qwen2.5-7B-1M") == ("Qwen/Qwen2.5-7B-Instruct-1M", 1_010_000)
    assert resolve_model_preset("qwen3.5-2b-1m") == ("Qwen/Qwen3.5-2B-Base", 1_048_576)
    assert resolve_model_preset("qwen3.5-2b-1m", context_length=524_288) == ("Qwen/Qwen3.5-2B-Base", 524_288)
    assert resolve_model_preset("Qwen/Qwen3-4B", context_length=None) == ("Qwen/Qwen3-4B", None)

    q35_raw = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 24,
            "max_position_embeddings": 262_144,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
        },
    }
    spec_nat = parse_model_spec(q35_raw, "Qwen/Qwen3.5-2B-Base")
    assert spec_nat.architecture == ModelArchitecture.QWEN3_5_TEXT
    assert spec_nat.context == ContextScalingConfig(262_144, 262_144, "native", 1.0)
    assert spec_nat.depth_profiles == DEPTH_PROFILES

    spec_yarn = parse_model_spec(q35_raw, "Qwen/Qwen3.5-2B-Base", context_length=1_048_576)
    assert spec_yarn.context.rope_type == "yarn"
    assert spec_yarn.context.effective_context_length == 1_048_576
    assert spec_yarn.context.factor == pytest.approx(4.0)

    q2_raw = {"model_type": "qwen2", "num_hidden_layers": 28, "max_position_embeddings": 1_010_000}
    spec_q2 = parse_model_spec(q2_raw, "Qwen/Qwen2.5-7B-Instruct-1M", context_length=1_010_000)
    assert spec_q2.architecture == ModelArchitecture.QWEN2
    assert spec_q2.context == ContextScalingConfig(1_010_000, 1_010_000, "native", 1.0)
    assert spec_q2.depth_profiles[Depth.LOW].stop_layer == 14

    q3_raw = {"model_type": "qwen3", "num_hidden_layers": 36, "max_position_embeddings": 40_960}
    spec_q3 = parse_model_spec(q3_raw, "Qwen/Qwen3-4B", context_length=1_048_576)
    assert spec_q3.architecture == ModelArchitecture.QWEN3
    assert spec_q3.context.rope_type == "yarn"
    assert spec_q3.context.factor == pytest.approx(1_048_576 / 40_960)

    assert MODEL_PRESETS["qwen4-35b-a3b"] == ("Qwen/Qwen4-35B-A3B", None)
    assert MODEL_PRESETS["qwen4-35b-a3b-1m"] == ("Qwen/Qwen4-35B-A3B", 1_048_576)
    assert resolve_model_preset("qwen4-35b-a3b") == ("Qwen/Qwen4-35B-A3B", None)
    assert resolve_model_preset("qwen4-35b-a3b-1m") == ("Qwen/Qwen4-35B-A3B", 1_048_576)

    q4_dense_raw = {
        "architectures": ["Qwen4ForCausalLM"],
        "num_hidden_layers": 16,
        "full_attention_interval": 4,
    }
    spec_q4d = parse_model_spec(q4_dense_raw, "Qwen/Qwen4-Dense")
    assert spec_q4d.architecture == ModelArchitecture.QWEN4_TEXT
    assert spec_q4d.full_attention_layers == (3, 7, 11, 15)
    assert spec_q4d.context == ContextScalingConfig(1_048_576, 1_048_576, "native", 1.0)
    assert spec_q4d.depth_profiles[Depth.LOW].stop_layer == 8

    q4_moe_arch_raw = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 40, "full_attention_interval": 4},
    }
    spec_q4m_arch = parse_model_spec(q4_moe_arch_raw, "Qwen/Qwen4-35B-A3B")
    assert spec_q4m_arch.architecture == ModelArchitecture.QWEN4_MOE_TEXT
    assert len(spec_q4m_arch.full_attention_layers) == 10
    assert spec_q4m_arch.depth_profiles[Depth.LOW].stop_layer == 20

    with pytest.raises(ValueError, match="Unsupported model architecture"):
        parse_model_spec({"model_type": "llama", "num_hidden_layers": 32}, "meta-llama/Llama-3-8B")


def test_select_required_safetensors_files_and_exports() -> None:
    weight_map: dict[str, str] = {"model.embed_tokens.weight": "model-00001-of-00004.safetensors"}
    for layer_idx in range(28):
        shard_num = 1 + (layer_idx // 7)
        weight_map[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = (
            f"model-0000{shard_num}-of-00004.safetensors"
        )
    weight_map["model.norm.weight"] = "model-00004-of-00004.safetensors"
    weight_map["lm_head.weight"] = "model-00004-of-00004.safetensors"

    required, total = select_required_safetensors_files(
        {"weight_map": weight_map},
        stop_layer=14,
        keep_fn=should_keep_torch_weight_key,
    )
    assert total == 4
    assert required == [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
    ]

    # Backward-compatible positional constructor for ModelLoadStats still works.
    stats = ModelLoadStats(12, 10, 100, 2, 1, 0, 1, 0)
    assert stats.loaded_shards == 0
    assert stats.total_shards == 0
    assert spotlight_mini.TorchSpotlightBackend is TorchSpotlightBackend
    assert spotlight_mini.ModelSpec is ModelSpec


def test_real_cached_qwen4_35b_a3b_spec_and_shard_selection() -> None:
    import json
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    cfg_path = Path(hf_hub_download("Qwen/Qwen4-35B-A3B", "config.json", local_files_only=True))
    idx_path = Path(hf_hub_download("Qwen/Qwen4-35B-A3B", "model.safetensors.index.json", local_files_only=True))
    raw_cfg = json.loads(cfg_path.read_text())
    index_data = json.loads(idx_path.read_text())

    spec = parse_model_spec(raw_cfg, "Qwen/Qwen4-35B-A3B")
    assert spec.architecture == ModelArchitecture.QWEN4_MOE_TEXT
    assert spec.num_hidden_layers == 40
    assert spec.full_attention_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert spec.context == ContextScalingConfig(1_048_576, 1_048_576, "native", 1.0)
    assert spec.depth_profiles[Depth.LOW].stop_layer == 20
    assert spec.depth_profiles[Depth.LOW].read_layers == (3, 7, 11, 15, 19)

    expected_shards = {
        Depth.LOW: 24,
        Depth.MED: 28,
        Depth.HIGH: 32,
        Depth.MAX: 33,
    }
    for depth, expected_count in expected_shards.items():
        req, total = select_required_safetensors_files(
            index_data,
            spec.depth_profiles[depth].stop_layer,
            should_keep_torch_weight_key,
        )
        assert total == 33
        assert len(req) == expected_count

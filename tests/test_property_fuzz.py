from __future__ import annotations

import math
import random

from spotlight_mini.prompt import align_offsets_to_lines, build_document_prefix
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    bm25_score_lines,
    build_fold_plan,
    estimate_line_tokens,
    normalize_scores,
    softmax_and_mask_prefix,
)
from spotlight_mini.backends.torch_backend import should_keep_torch_weight_key
from spotlight_mini.types import (
    Depth,
    Fold,
    Keep,
    LinePooling,
    ModelArchitecture,
    TokenLineMap,
    build_depth_profiles,
    parse_model_spec,
    select_required_safetensors_files,
)


def _random_lines(rng: random.Random, n_lines: int) -> list[str]:
    alphabet = "abcde01234 _-:;./(){}"
    out: list[str] = []
    for _ in range(n_lines):
        length = rng.randint(0, 48)
        out.append("".join(rng.choice(alphabet) for _ in range(length)))
    return out


def _random_token_offsets(rng: random.Random, prefix_len: int, suffix_len: int) -> tuple[list[tuple[int, int]], int]:
    offsets: list[tuple[int, int]] = []
    if rng.random() < 0.7:
        offsets.append((0, 0))  # BOS
    pos = 0
    while pos < prefix_len:
        step = rng.randint(1, max(1, min(12, prefix_len - pos)))
        offsets.append((pos, pos + step))
        pos += step
    doc_token_end = len(offsets)
    total_len = prefix_len + suffix_len
    while pos < total_len:
        step = rng.randint(1, max(1, min(12, total_len - pos)))
        offsets.append((pos, pos + step))
        pos += step
    return offsets, doc_token_end


def test_deterministic_stateful_property_fuzz_10k_ops_50_seeds() -> None:
    num_seeds = 50
    ops_per_seed = 220
    total_ops = 0

    for seed in range(num_seeds):
        rng = random.Random(seed + 1337)
        lines = _random_lines(rng, rng.randint(1, 25))
        for _ in range(ops_per_seed):
            op = rng.randrange(8)
            total_ops += 1

            if op == 0:
                action = rng.randrange(4)
                if action == 0 and len(lines) < 60:
                    lines.append("".join(rng.choice("xyz_123 ") for _ in range(rng.randint(0, 40))))
                elif action == 1 and lines:
                    idx = rng.randrange(len(lines))
                    lines[idx] = "".join(rng.choice("def foo bar	") for _ in range(rng.randint(0, 35)))
                elif action == 2 and len(lines) > 1:
                    lines.pop(rng.randrange(len(lines)))
                else:
                    lines = _random_lines(rng, rng.randint(0, 20))

            elif op == 1:
                # TokenLineMap invariants on arbitrary token splits including multi-line tokens
                prefix, spans = build_document_prefix(lines)
                suffix_len = rng.randint(1, 30)
                offsets, doc_end = _random_token_offsets(rng, len(prefix), suffix_len)
                tmap = align_offsets_to_lines(offsets, spans, doc_token_end=doc_end, num_lines=len(lines))

                assert len(tmap.token_to_line) == len(offsets)
                assert tmap.doc_token_end == doc_end
                assert tmap.num_lines == len(lines)
                for idx, mapped in enumerate(tmap.token_to_line):
                    if idx >= doc_end:
                        assert mapped is None, "suffix tokens must never map to document lines"
                    if mapped is not None:
                        assert 0 <= mapped < len(lines)

            elif op == 2:
                # Sink-aware softmax + pooling + normalization + multi-query shape contract
                prefix, spans = build_document_prefix(lines)
                offsets, doc_end = _random_token_offsets(rng, len(prefix), rng.randint(1, 15))
                tmap = align_offsets_to_lines(offsets, spans, doc_token_end=doc_end, num_lines=len(lines))
                n_queries = rng.randint(1, 4)
                n_layers = rng.randint(1, 3)
                n_heads = rng.randint(1, 4)
                prefix_len = len(offsets)

                all_scores: list[list[float]] = []
                for _q in range(n_queries):
                    logits = [
                        [[rng.uniform(-10.0, 15.0) for _ in range(prefix_len)] for _ in range(n_heads)]
                        for _ in range(n_layers)
                    ]
                    probs = softmax_and_mask_prefix(logits, tmap)
                    for l_idx in range(n_layers):
                        for h_idx in range(n_heads):
                            for t_idx, val in enumerate(probs[l_idx][h_idx]):
                                assert math.isfinite(val) and 0.0 <= val <= 1.0
                                if tmap.token_to_line[t_idx] is None:
                                    assert val == 0.0

                    # Wrap as 1 cue token: shape (L, H, 1, P)
                    attn_4d = [[[probs[l][h]] for h in range(n_heads)] for l in range(n_layers)]
                    pooling = rng.choice([LinePooling.MAX, LinePooling.TOP_K_MEAN])
                    top_k = rng.randint(1, 5)
                    scores = aggregate_attention_to_lines(attn_4d, tmap, pooling=pooling, top_k=top_k)
                    assert len(scores) == len(lines)
                    assert all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores)
                    all_scores.append(scores)

                assert len(all_scores) == n_queries
                assert all(len(row) == len(lines) for row in all_scores)

            elif op == 3:
                # FoldSegment total coverage, strict ascending order, merge hygiene, and budget invariant
                scores = normalize_scores([rng.uniform(0.0, 1.0) for _ in lines])
                max_tokens = rng.randint(0, max(1, sum(estimate_line_tokens(l) for l in lines) + 10))
                halo = rng.randint(0, 4)
                segments = build_fold_plan(lines, scores, max_tokens=max_tokens, halo=halo)

                if not lines:
                    assert segments == []
                else:
                    cursor = 0
                    kept_tokens = 0
                    prev_kind: type | None = None
                    for seg in segments:
                        assert seg.start_line == cursor
                        assert seg.start_line < seg.end_line
                        assert type(seg) is not prev_kind, "adjacent segments of same kind must be merged"
                        prev_kind = type(seg)
                        cursor = seg.end_line
                        if isinstance(seg, Keep):
                            kept_tokens += sum(
                                estimate_line_tokens(lines[i]) for i in range(seg.start_line, seg.end_line)
                            )
                        else:
                            assert isinstance(seg, Fold)
                            assert seg.max_score == max(scores[seg.start_line:seg.end_line])
                    assert cursor == len(lines)
                    assert kept_tokens <= max_tokens

            elif op == 4:
                # Normalization & BM25 bounds / all-zero stability
                raw = [rng.choice([0.0, -0.5, rng.uniform(0.0, 100.0)]) for _ in range(rng.randint(0, 30))]
                normed = normalize_scores(raw)
                assert len(normed) == len(raw)
                assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in normed)
                if all(x <= 0.0 for x in raw):
                    assert all(x == 0.0 for x in normed)

                q = "".join(rng.choice("abcde _") for _ in range(rng.randint(0, 20)))
                bm = bm25_score_lines(lines, q)
                assert len(bm) == len(lines)
                assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in bm)

            elif op == 5:
                # build_depth_profiles invariants across random hybrid and full-attention layer counts
                n_layers = rng.randint(1, 96)
                is_hybrid = rng.random() < 0.5 and n_layers >= 2
                if is_hybrid:
                    k_fa = rng.randint(1, n_layers - 1)
                    fa_layers = sorted(rng.sample(range(n_layers), k_fa))
                else:
                    fa_layers = None
                profiles = build_depth_profiles(n_layers, fa_layers)
                prev_stop = 0
                fa_set = set(fa_layers) if fa_layers is not None else set(range(n_layers))
                for d in (Depth.LOW, Depth.MED, Depth.HIGH, Depth.MAX):
                    prof = profiles[d]
                    assert 1 <= prof.stop_layer <= n_layers
                    assert prof.stop_layer >= prev_stop
                    prev_stop = prof.stop_layer
                    rl = prof.read_layers
                    assert len(rl) >= 1
                    assert rl == tuple(sorted(set(rl)))
                    assert rl[-1] == prof.stop_layer - 1
                    assert all(0 <= l < prof.stop_layer and l in fa_set for l in rl)
                    if not is_hybrid:
                        if prof.stop_layer <= 4:
                            assert rl == tuple(range(prof.stop_layer))
                        else:
                            assert 3 <= len(rl) <= 6
                            assert rl[0] >= prof.stop_layer // 3

            elif op == 6:
                # parse_model_spec invariants across supported families & native vs YaRN scaling
                arch_choice = rng.choice(
                    ["qwen3_5_text", "qwen3_5", "qwen4_moe_text", "qwen4_moe", "qwen4_text", "qwen4", "qwen2", "qwen3"]
                )
                n_layers = rng.randint(4, 64)
                native_ctx = rng.choice([4096, 32768, 40960, 262144, 1010000, 1_048_576])
                req_ctx = rng.choice([None, native_ctx // 2, native_ctx, native_ctx * 2, 1_048_576])
                if arch_choice in ("qwen3_5_text", "qwen3_5", "qwen4_moe_text", "qwen4_moe", "qwen4_text", "qwen4"):
                    layer_types = [
                        "full_attention" if (i + 1) % 4 == 0 or i == n_layers - 1 else "linear_attention"
                        for i in range(n_layers)
                    ]
                    if arch_choice in ("qwen3_5_text", "qwen3_5"):
                        inner_type = "qwen3_5_text"
                        expected_arch = ModelArchitecture.QWEN3_5_TEXT
                    elif arch_choice in ("qwen4_moe_text", "qwen4_moe"):
                        inner_type = "qwen4_moe_text"
                        expected_arch = ModelArchitecture.QWEN4_MOE_TEXT
                    else:
                        inner_type = "qwen4_text"
                        expected_arch = ModelArchitecture.QWEN4_TEXT
                    raw_cfg = {
                        "model_type": arch_choice,
                        "text_config": {
                            "model_type": inner_type,
                            "num_hidden_layers": n_layers,
                            "max_position_embeddings": native_ctx,
                            "layer_types": layer_types,
                        },
                    }
                else:
                    raw_cfg = {
                        "model_type": arch_choice,
                        "num_hidden_layers": n_layers,
                        "max_position_embeddings": native_ctx,
                    }
                    expected_arch = ModelArchitecture.QWEN2 if arch_choice == "qwen2" else ModelArchitecture.QWEN3

                spec = parse_model_spec(raw_cfg, f"test/{arch_choice}", context_length=req_ctx)
                assert spec.architecture == expected_arch
                assert spec.num_hidden_layers == n_layers
                if req_ctx is not None and req_ctx > native_ctx:
                    assert spec.context.rope_type == "yarn"
                    assert spec.context.effective_context_length == req_ctx
                    assert spec.context.factor == req_ctx / native_ctx
                else:
                    assert spec.context.rope_type == "native"
                    assert spec.context.effective_context_length == native_ctx
                    assert spec.context.factor == 1.0

            elif op == 7:
                # select_required_safetensors_files subset/monotonicity/completeness invariants
                n_layers = rng.randint(4, 48)
                n_shards = rng.randint(1, 8)
                weight_map: dict[str, str] = {"model.embed_tokens.weight": f"model-00001-of-0000{n_shards}.safetensors"}
                for l_idx in range(n_layers):
                    s_idx = 1 + min(n_shards - 1, (l_idx * n_shards) // n_layers)
                    weight_map[f"model.layers.{l_idx}.self_attn.q_proj.weight"] = (
                        f"model-0000{s_idx}-of-0000{n_shards}.safetensors"
                    )
                weight_map["model.norm.weight"] = f"model-0000{n_shards}-of-0000{n_shards}.safetensors"
                weight_map["lm_head.weight"] = f"model-0000{n_shards}-of-0000{n_shards}.safetensors"
                stop_lo = rng.randint(1, n_layers)
                stop_hi = rng.randint(stop_lo, n_layers)
                req_lo, tot_lo = select_required_safetensors_files(
                    {"weight_map": weight_map}, stop_lo, should_keep_torch_weight_key
                )
                req_hi, tot_hi = select_required_safetensors_files(
                    {"weight_map": weight_map}, stop_hi, should_keep_torch_weight_key
                )
                assert tot_lo == tot_hi == len(set(weight_map.values()))
                assert req_lo == sorted(set(req_lo))
                assert set(req_lo).issubset(set(req_hi))
                assert len(req_hi) <= tot_hi
                assert f"model-00001-of-0000{n_shards}.safetensors" in req_lo

    assert total_ops >= 10_000

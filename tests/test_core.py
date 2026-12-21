from __future__ import annotations

import math
import pytest

from spotlight_mini.types import (
    DEPTH_PROFILES,
    Depth,
    Fold,
    Keep,
    LinePooling,
    SpotlightRequest,
    TokenLineMap,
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
        (0, 0),            # BOS
        (0, header_end),   # framing header
        (l0_s, l0_s + 5),  # "alpha"
        (l0_s + 5, l0_e),  # " = 1"
        (l0_e, l1_s),      # pure newline
        (l1_s, l1_e),      # "beta = 2"
        (l1_e, l2_s + 5),  # newline + "gamma" -> overlaps line 2 only
        (l2_s + 5, l2_e),  # " = 3"
        (l2_e, len(prefix)),
        (len(prefix), len(full_text)),  # query suffix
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

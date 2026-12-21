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
from spotlight_mini.types import Fold, Keep, LinePooling, TokenLineMap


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
    # 50 seeds x 220 randomized ops = 11,000 stateful operations
    num_seeds = 50
    ops_per_seed = 220
    total_ops = 0

    for seed in range(num_seeds):
        rng = random.Random(seed + 1337)
        # Stateful session accumulator across ops in this seed
        lines = _random_lines(rng, rng.randint(1, 25))
        for _ in range(ops_per_seed):
            op = rng.randrange(5)
            total_ops += 1

            if op == 0:
                # Mutate document lines (append, edit, delete, or reset)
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

            else:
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

    assert total_ops >= 10_000

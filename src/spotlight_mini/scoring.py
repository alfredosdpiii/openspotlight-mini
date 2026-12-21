from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np

from spotlight_mini.types import Fold, FoldSegment, Keep, LinePooling, TokenLineMap


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Scale non-negative scores into [0.0, 1.0]; non-finite values clamp to 0.0 and all-zero stays all-zero."""
    cleaned: list[float] = []
    max_val = 0.0
    for val in scores:
        if not math.isfinite(val) or val <= 0.0:
            cleaned.append(0.0)
        else:
            fval = float(val)
            cleaned.append(fval)
            if fval > max_val:
                max_val = fval
    if max_val <= 0.0:
        return [0.0] * len(cleaned)
    return [min(1.0, val / max_val) for val in cleaned]


def softmax_and_mask_prefix(
    logits: Any,
    token_line_map: TokenLineMap,
) -> np.ndarray:
    """Compute softmax over the full causal prefix (retaining BOS/framing sinks), then zero unmapped tokens."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)

    max_logits = np.max(arr, axis=-1, keepdims=True)
    shifted = np.where(np.isfinite(arr), arr - max_logits, -np.inf)
    exp_vals = np.exp(shifted)
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    probs = np.divide(exp_vals, denom, out=np.zeros_like(exp_vals), where=denom > 0.0)

    prefix_len = probs.shape[-1]
    keep_mask = np.zeros(prefix_len, dtype=np.bool_)
    limit = min(prefix_len, token_line_map.doc_token_end, len(token_line_map.token_to_line))
    for idx in range(limit):
        if token_line_map.token_to_line[idx] is not None:
            keep_mask[idx] = True

    probs[..., ~keep_mask] = 0.0
    return probs.astype(np.float32)


def _pool_token_scores_to_lines(
    token_scores: np.ndarray,
    token_line_map: TokenLineMap,
    pooling: LinePooling,
    top_k: int,
) -> list[float]:
    num_lines = token_line_map.num_lines
    if num_lines == 0:
        return []

    buckets: list[list[float]] = [[] for _ in range(num_lines)]
    limit = min(len(token_scores), token_line_map.doc_token_end, len(token_line_map.token_to_line))
    for tok_idx in range(limit):
        line_idx = token_line_map.token_to_line[tok_idx]
        if line_idx is not None and 0 <= line_idx < num_lines:
            val = float(token_scores[tok_idx])
            if math.isfinite(val) and val > 0.0:
                buckets[line_idx].append(val)
            else:
                buckets[line_idx].append(0.0)

    k = max(1, int(top_k))
    raw_scores: list[float] = []
    for bucket in buckets:
        if not bucket:
            raw_scores.append(0.0)
        elif pooling == LinePooling.MAX:
            raw_scores.append(max(bucket))
        else:
            bucket.sort(reverse=True)
            chosen = bucket[:k]
            raw_scores.append(sum(chosen) / len(chosen))

    return normalize_scores(raw_scores)


def _prepare_masked_head_attn(
    attn: Any,
    token_line_map: TokenLineMap,
    neutral_attn: Any | None = None,
) -> np.ndarray:
    arr = np.asarray(attn, dtype=np.float64)
    if arr.ndim == 4:
        arr = np.mean(arr, axis=2)
    elif arr.ndim != 3:
        raise ValueError(f"Expected 3D or 4D attention tensor, got shape {arr.shape}")

    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)

    if neutral_attn is not None:
        neut = np.asarray(neutral_attn, dtype=np.float64)
        if neut.ndim == 4:
            neut = np.mean(neut, axis=2)
        if neut.shape != arr.shape:
            raise ValueError(f"neutral_attn shape {neut.shape} does not match attn shape {arr.shape}")
        neut = np.where(np.isfinite(neut) & (neut > 0.0), neut, 0.0)
        arr = np.maximum(arr - neut, 0.0)

    prefix_len = arr.shape[-1]
    keep_mask = np.zeros(prefix_len, dtype=np.bool_)
    limit = min(prefix_len, token_line_map.doc_token_end, len(token_line_map.token_to_line))
    for idx in range(limit):
        if token_line_map.token_to_line[idx] is not None:
            keep_mask[idx] = True
    arr[..., ~keep_mask] = 0.0
    return arr


def aggregate_attention_to_lines(
    attn: Any,
    token_line_map: TokenLineMap,
    pooling: LinePooling = LinePooling.TOP_K_MEAN,
    top_k: int = 3,
    head_weights: Any | None = None,
    neutral_attn: Any | None = None,
) -> list[float]:
    """Aggregate (L, H, [C,] P) post-softmax prefix attention into normalized per-line scores."""
    if token_line_map.num_lines == 0:
        return []

    arr = _prepare_masked_head_attn(attn, token_line_map, neutral_attn=neutral_attn)
    num_layers, num_heads, _ = arr.shape

    if head_weights is not None:
        weights = np.asarray(head_weights, dtype=np.float64).reshape(num_layers, num_heads)
        weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
        total_weight = float(np.sum(weights))
        if total_weight <= 0.0:
            return [0.0] * token_line_map.num_lines
        token_scores = np.tensordot(weights / total_weight, arr, axes=([0, 1], [0, 1]))
    else:
        token_scores = np.mean(arr, axis=(0, 1))

    return _pool_token_scores_to_lines(token_scores, token_line_map, pooling=pooling, top_k=top_k)


def per_head_line_scores(
    attn: Any,
    token_line_map: TokenLineMap,
    pooling: LinePooling = LinePooling.TOP_K_MEAN,
    top_k: int = 3,
    neutral_attn: Any | None = None,
) -> np.ndarray:
    """Compute normalized line scores independently for each (layer, head) pair."""
    arr = _prepare_masked_head_attn(attn, token_line_map, neutral_attn=neutral_attn)
    num_layers, num_heads, _ = arr.shape
    out = np.zeros((num_layers, num_heads, token_line_map.num_lines), dtype=np.float32)
    for l_idx in range(num_layers):
        for h_idx in range(num_heads):
            out[l_idx, h_idx] = _pool_token_scores_to_lines(
                arr[l_idx, h_idx], token_line_map, pooling=pooling, top_k=top_k
            )
    return out


def estimate_line_tokens(line: str) -> int:
    """Fast deterministic token-count estimate (~4 chars/token, minimum 1 per line)."""
    return max(1, (len(line) + 3) // 4)


def build_fold_plan(
    lines: Sequence[str],
    scores: Sequence[float],
    max_tokens: int,
    halo: int = 2,
    token_counts: Sequence[int] | None = None,
) -> list[FoldSegment]:
    """Select highest-scoring lines plus neighbor halo within max_tokens, preserving line order."""
    n = len(lines)
    if n == 0:
        return []
    if len(scores) != n:
        raise ValueError(f"scores length ({len(scores)}) must match lines length ({n})")

    costs = [
        max(1, int(token_counts[i])) if token_counts is not None else estimate_line_tokens(lines[i])
        for i in range(n)
    ]
    budget = max(0, int(max_tokens))
    halo_r = max(0, int(halo))

    ranked = sorted(range(n), key=lambda idx: (-scores[idx], idx))
    kept = [False] * n
    used_tokens = 0

    for center in ranked:
        if used_tokens >= budget:
            break
        candidates = [center]
        for dist in range(1, halo_r + 1):
            if center - dist >= 0:
                candidates.append(center - dist)
            if center + dist < n:
                candidates.append(center + dist)

        for idx in candidates:
            if not kept[idx] and used_tokens + costs[idx] <= budget:
                kept[idx] = True
                used_tokens += costs[idx]

    segments: list[FoldSegment] = []
    idx = 0
    while idx < n:
        state = kept[idx]
        start = idx
        while idx < n and kept[idx] == state:
            idx += 1
        if state:
            segments.append(Keep(start_line=start, end_line=idx))
        else:
            segments.append(Fold(start_line=start, end_line=idx, max_score=max(scores[start:idx])))
    return segments


def render_folded(lines: Sequence[str], segments: Sequence[FoldSegment]) -> str:
    """Render kept lines verbatim and replace folded spans with 1-indexed range markers."""
    out: list[str] = []
    for seg in segments:
        if isinstance(seg, Keep):
            out.extend(lines[seg.start_line : seg.end_line])
        else:
            out.append(f"... [folded lines {seg.start_line + 1}-{seg.end_line}] ...")
    return "\n".join(out)


def _tokenize_for_bm25(text: str) -> list[str]:
    terms: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lower = raw.lower()
        terms.append(lower)
        subterms = [sub.lower() for sub in _CAMEL_RE.findall(raw)]
        if len(subterms) > 1:
            terms.extend(subterms)
    return terms


def bm25_score_lines(
    lines: Sequence[str],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Local Okapi BM25 baseline over lines, normalized to [0.0, 1.0]."""
    n = len(lines)
    if n == 0:
        return []
    query_terms = _tokenize_for_bm25(query)
    if not query_terms:
        return [0.0] * n

    doc_terms = [_tokenize_for_bm25(line) for line in lines]
    doc_lens = [len(t) for t in doc_terms]
    avgdl = sum(doc_lens) / n if n > 0 else 0.0
    if avgdl <= 0.0:
        return [0.0] * n

    df: dict[str, int] = {}
    tfs: list[dict[str, int]] = []
    for terms in doc_terms:
        counts: dict[str, int] = {}
        for term in terms:
            counts[term] = counts.get(term, 0) + 1
        tfs.append(counts)
        for term in counts:
            df[term] = df.get(term, 0) + 1

    unique_q = set(query_terms)
    idf: dict[str, float] = {
        term: math.log(1.0 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
        for term in unique_q
    }

    raw_scores: list[float] = []
    for idx, counts in enumerate(tfs):
        dl = doc_lens[idx]
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf[term] * (tf * (k1 + 1.0) / denom)
        raw_scores.append(score)

    return normalize_scores(raw_scores)


def head_tail_score_lines(
    lines: Sequence[str],
    head_ratio: float = 0.2,
    tail_ratio: float = 0.2,
) -> list[float]:
    """Positional head+tail truncation baseline scoring edges highest and middle lowest."""
    n = len(lines)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    head_cut = max(1, int(round(n * head_ratio)))
    tail_cut = max(1, int(round(n * tail_ratio)))
    mid = (n - 1) / 2.0
    raw: list[float] = []
    for idx in range(n):
        edge_prox = abs(idx - mid) / mid if mid > 0 else 1.0
        bonus = 0.5 if (idx < head_cut or idx >= n - tail_cut) else 0.0
        raw.append(edge_prox + bonus)
    return normalize_scores(raw)


def roc_auc(labels: Sequence[int | bool], scores: Sequence[float]) -> float:
    """Exact average-rank Mann-Whitney U ROC-AUC handling ties."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    positives = [i for i, y in enumerate(labels) if bool(y)]
    negatives = [i for i, y in enumerate(labels) if not bool(y)]
    if not positives or not negatives:
        raise ValueError("roc_auc requires at least one positive and one negative label")

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    idx = 0
    while idx < len(order):
        end = idx
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[idx]]:
            end += 1
        avg_rank = 0.5 * (idx + end) + 1.0
        for pos in range(idx, end + 1):
            ranks[order[pos]] = avg_rank
        idx = end + 1

    n_pos = len(positives)
    n_neg = len(negatives)
    pos_rank_sum = sum(ranks[i] for i in positives)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def top_k_hit(labels: Sequence[int | bool], scores: Sequence[float], k: int = 5) -> float:
    """Return 1.0 if at least one positive label appears in the top-k highest-scoring lines, else 0.0."""
    if not labels:
        return 0.0
    top_indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: max(1, k)]
    return 1.0 if any(bool(labels[i]) for i in top_indices) else 0.0


def recall_at_k(labels: Sequence[int | bool], scores: Sequence[float], k: int = 5) -> float:
    """Fraction of positive labels captured within the top-k highest-scoring lines."""
    total_pos = sum(1 for y in labels if bool(y))
    if total_pos == 0:
        return 0.0
    top_indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: max(1, k)]
    found = sum(1 for i in top_indices if bool(labels[i]))
    return found / total_pos

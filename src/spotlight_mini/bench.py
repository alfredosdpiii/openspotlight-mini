from __future__ import annotations

import json
import resource
import time
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from spotlight_mini.backends import create_backend
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    bm25_score_lines,
    head_tail_score_lines,
    per_head_line_scores,
    recall_at_k,
    roc_auc,
    top_k_hit,
)
from spotlight_mini.types import (
    DEFAULT_MODEL_ID,
    Depth,
    LinePooling,
    depth_rank,
    resolve_backend_depth_profile,
)


def default_cases_path() -> Path:
    return Path(__file__).resolve().parents[2] / "bench" / "eval_cases.json"


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _labels_for_case(case: dict[str, Any]) -> list[int]:
    n = len(case["lines"])
    target_set = set(case["target_lines"])
    return [1 if i in target_set else 0 for i in range(n)]


def _summarize_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"mean_roc_auc": 0.0, "mean_top5_hit": 0.0, "mean_recall_at_5": 0.0, "mean_latency_ms": 0.0}
    semantic_rows = [r for r in rows if r.get("semantic")]
    lexical_rows = [r for r in rows if not r.get("semantic")]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    def _avg(subset: Sequence[dict[str, Any]], key: str) -> float:
        return round(sum(float(x[key]) for x in subset) / len(subset), 4) if subset else 0.0

    return {
        "cases": len(rows),
        "mean_roc_auc": _avg(rows, "roc_auc"),
        "mean_top5_hit": _avg(rows, "top5_hit"),
        "mean_recall_at_5": _avg(rows, "recall_at_5"),
        "mean_latency_ms": round(sum(float(x["latency_ms"]) for x in rows) / len(rows), 2),
        "semantic_mean_roc_auc": _avg(semantic_rows, "roc_auc"),
        "semantic_mean_top5_hit": _avg(semantic_rows, "top5_hit"),
        "lexical_mean_roc_auc": _avg(lexical_rows, "roc_auc"),
        "lexical_mean_top5_hit": _avg(lexical_rows, "top5_hit"),
        "by_category": {
            cat: {
                "cases": len(items),
                "mean_roc_auc": _avg(items, "roc_auc"),
                "mean_top5_hit": _avg(items, "top5_hit"),
            }
            for cat, items in sorted(by_cat.items())
        },
    }


def _evaluate_scores(
    case: dict[str, Any],
    scores: Sequence[float],
    latency_ms: float = 0.0,
    tokens_read: int = 0,
) -> dict[str, Any]:
    labels = _labels_for_case(case)
    return {
        "id": case["id"],
        "category": case["category"],
        "semantic": bool(case.get("semantic", False)),
        "num_lines": len(case["lines"]),
        "target_lines": case["target_lines"],
        "roc_auc": round(roc_auc(labels, scores), 4),
        "top5_hit": round(top_k_hit(labels, scores, k=5), 4),
        "recall_at_5": round(recall_at_k(labels, scores, k=5), 4),
        "latency_ms": round(latency_ms, 2),
        "tokens_read": tokens_read,
        "top5_lines": sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:5],
    }


def _compute_loocv_head_weights(
    per_case_head_aucs: np.ndarray,
    exclude_idx: int,
    top_fraction: float = 0.35,
) -> np.ndarray:
    """Out-of-sample head weights computed from all cases except exclude_idx."""
    mask = np.ones(per_case_head_aucs.shape[0], dtype=bool)
    mask[exclude_idx] = False
    mean_auc = np.mean(per_case_head_aucs[mask], axis=0)
    excess = np.maximum(mean_auc - 0.55, 0.0)
    flat = excess.reshape(-1)
    k = max(1, int(round(flat.size * top_fraction)))
    thresh = float(np.partition(flat, flat.size - k)[flat.size - k])
    weights = np.where(excess >= thresh, excess**2, 0.0)
    if float(np.sum(weights)) <= 0.0:
        return np.ones_like(mean_auc)
    return weights


def run_benchmark(
    cases_path: Path | None = None,
    depths: Sequence[Depth] = (Depth.LOW, Depth.MED, Depth.MAX),
    backend_name: str = "auto",
    model_id: str = DEFAULT_MODEL_ID,
    pooling: LinePooling = LinePooling.TOP_K_MEAN,
    top_k: int = 3,
    cue_mode: str = "query_and_cue",
    local_files_only: bool = False,
    backend: Any | None = None,
    context_length: int | None = None,
    prefill_chunk_size: int = 4096,
) -> dict[str, Any]:
    path = cases_path or default_cases_path()
    cases: list[dict[str, Any]] = json.loads(path.read_text())

    head_tail_rows = [
        _evaluate_scores(case, head_tail_score_lines(case["lines"]))
        for case in cases
    ]
    bm25_rows = [
        _evaluate_scores(case, bm25_score_lines(case["lines"], case["query"]))
        for case in cases
    ]

    max_depth = max(depths, key=depth_rank)
    if backend is None:
        backend = create_backend(
            backend=backend_name,
            model_id=model_id,
            max_depth=max_depth,
            cue_mode=cue_mode,
            local_files_only=local_files_only,
            context_length=context_length,
            prefill_chunk_size=prefill_chunk_size,
        )

    load_stats = asdict(backend.load_stats) if hasattr(backend, "load_stats") else None
    raw_arch = getattr(backend, "architecture", None)
    architecture = raw_arch.value if isinstance(raw_arch, Enum) else (str(raw_arch) if raw_arch is not None else None)
    resolved_context_length = getattr(backend, "context_length", None)

    depth_results: dict[str, Any] = {}
    for depth in depths:
        profile = resolve_backend_depth_profile(backend, depth)
        raw_rows: list[dict[str, Any]] = []
        neut_rows: list[dict[str, Any]] = []

        num_read = len(profile.read_layers)
        num_heads: int | None = None
        raw_head_aucs: list[np.ndarray] = []
        neut_head_aucs: list[np.ndarray] = []
        cached_probs_for_loocv: list[tuple[dict[str, Any], Any, np.ndarray, np.ndarray]] = []

        for case in cases:
            labels = _labels_for_case(case)

            resp_raw, per_head_raw = backend.score_prompt_detailed(
                lines=case["lines"],
                queries=[case["query"]],
                profile=profile,
                pooling=pooling,
                top_k=top_k,
                subtract_neutral=False,
                include_per_head=True,
                cue_mode=cue_mode,
            )
            raw_rows.append(
                _evaluate_scores(
                    case,
                    resp_raw.scores[0],
                    latency_ms=resp_raw.latency_ms,
                    tokens_read=resp_raw.tokens_read,
                )
            )
            ph_raw = per_head_raw[0]
            if num_heads is None:
                num_heads = int(ph_raw.shape[1])
            aucs_raw = np.zeros((num_read, num_heads), dtype=np.float64)
            for l_idx in range(num_read):
                for h_idx in range(num_heads):
                    aucs_raw[l_idx, h_idx] = roc_auc(labels, ph_raw[l_idx, h_idx])
            raw_head_aucs.append(aucs_raw)

            if hasattr(backend, "_capture_query_probs"):
                t0 = time.perf_counter()
                tmap, q_probs_list, neut_probs, tok_count = backend._capture_query_probs(
                    lines=case["lines"],
                    queries=[case["query"]],
                    profile=profile,
                    subtract_neutral=True,
                    cue_mode=cue_mode,
                )
                q_probs = q_probs_list[0]
                neut_scores = aggregate_attention_to_lines(
                    q_probs,
                    tmap,
                    pooling=pooling,
                    top_k=top_k,
                    neutral_attn=neut_probs,
                )
                neut_ms = (time.perf_counter() - t0) * 1000.0
                ph_neut = per_head_line_scores(
                    q_probs,
                    tmap,
                    pooling=pooling,
                    top_k=top_k,
                    neutral_attn=neut_probs,
                )
                cached_probs_for_loocv.append((case, tmap, q_probs, neut_probs))
            else:
                resp_neut, per_head_neut = backend.score_prompt_detailed(
                    lines=case["lines"],
                    queries=[case["query"]],
                    profile=profile,
                    pooling=pooling,
                    top_k=top_k,
                    subtract_neutral=True,
                    include_per_head=True,
                    cue_mode=cue_mode,
                )
                neut_scores = resp_neut.scores[0]
                neut_ms = resp_neut.latency_ms
                tok_count = resp_neut.tokens_read
                ph_neut = per_head_neut[0]

            neut_rows.append(
                _evaluate_scores(
                    case,
                    neut_scores,
                    latency_ms=neut_ms,
                    tokens_read=tok_count,
                )
            )
            aucs_neut = np.zeros((num_read, num_heads), dtype=np.float64)
            for l_idx in range(num_read):
                for h_idx in range(num_heads):
                    aucs_neut[l_idx, h_idx] = roc_auc(labels, ph_neut[l_idx, h_idx])
            neut_head_aucs.append(aucs_neut)

        raw_head_stack = np.stack(raw_head_aucs, axis=0)
        neut_head_stack = np.stack(neut_head_aucs, axis=0)

        per_head_table: list[dict[str, Any]] = []
        for l_idx, layer_num in enumerate(profile.read_layers):
            for h_idx in range(num_heads or 0):
                per_head_table.append(
                    {
                        "layer": layer_num,
                        "head": h_idx,
                        "raw_mean_roc_auc": round(float(np.mean(raw_head_stack[:, l_idx, h_idx])), 4),
                        "neutral_sub_mean_roc_auc": round(float(np.mean(neut_head_stack[:, l_idx, h_idx])), 4),
                    }
                )
        per_head_table.sort(key=lambda item: -item["neutral_sub_mean_roc_auc"])

        loocv_rows: list[dict[str, Any]] = []
        if cached_probs_for_loocv and len(cases) > 1:
            for idx, (case, tmap, q_probs, neut_probs) in enumerate(cached_probs_for_loocv):
                hw = _compute_loocv_head_weights(neut_head_stack, exclude_idx=idx)
                cal_scores = aggregate_attention_to_lines(
                    q_probs,
                    tmap,
                    pooling=pooling,
                    top_k=top_k,
                    head_weights=hw,
                    neutral_attn=neut_probs,
                )
                loocv_rows.append(
                    _evaluate_scores(
                        case,
                        cal_scores,
                        latency_ms=neut_rows[idx]["latency_ms"],
                        tokens_read=neut_rows[idx]["tokens_read"],
                    )
                )

        depth_results[depth.value] = {
            "stop_layer": profile.stop_layer,
            "read_layers": list(profile.read_layers),
            "raw": {
                "summary": _summarize_metrics(raw_rows),
                "cases": raw_rows,
            },
            "neutral_subtracted": {
                "summary": _summarize_metrics(neut_rows),
                "cases": neut_rows,
            },
            "calibrated_loocv": {
                "summary": _summarize_metrics(loocv_rows),
                "cases": loocv_rows,
            }
            if loocv_rows
            else None,
            "per_head_diagnostics": per_head_table,
            "peak_rss_mb": _peak_rss_mb(),
        }

    return {
        "model": backend.model_id,
        "architecture": architecture,
        "context_length": resolved_context_length,
        "backend": backend.backend_name,
        "device": backend.device,
        "pooling": pooling.value,
        "top_k": top_k,
        "cue_mode": cue_mode,
        "cases_path": str(path),
        "num_cases": len(cases),
        "load_stats": load_stats,
        "peak_rss_mb": _peak_rss_mb(),
        "baselines": {
            "head_tail": {
                "summary": _summarize_metrics(head_tail_rows),
                "cases": head_tail_rows,
            },
            "bm25": {
                "summary": _summarize_metrics(bm25_rows),
                "cases": bm25_rows,
            },
        },
        "depths": depth_results,
    }


def format_benchmark_table(report: dict[str, Any]) -> str:
    rows: list[tuple[str, dict[str, Any]]] = [
        ("head_tail", report["baselines"]["head_tail"]["summary"]),
        ("bm25", report["baselines"]["bm25"]["summary"]),
    ]
    for depth_name, payload in report["depths"].items():
        rows.append((f"{depth_name}:raw", payload["raw"]["summary"]))
        rows.append((f"{depth_name}:neutral_sub", payload["neutral_subtracted"]["summary"]))
        if payload.get("calibrated_loocv"):
            rows.append((f"{depth_name}:cal_loocv", payload["calibrated_loocv"]["summary"]))

    header = f"{'Method':<20} {'AUC':>7} {'SemAUC':>7} {'LexAUC':>7} {'Top5Hit':>8} {'Rec@5':>7} {'Lat(ms)':>9}"
    lines = [header, "-" * len(header)]
    for name, s in rows:
        lines.append(
            f"{name:<20} "
            f"{s['mean_roc_auc']:>7.4f} "
            f"{s['semantic_mean_roc_auc']:>7.4f} "
            f"{s['lexical_mean_roc_auc']:>7.4f} "
            f"{s['mean_top5_hit']:>8.4f} "
            f"{s['mean_recall_at_5']:>7.4f} "
            f"{s['mean_latency_ms']:>9.1f}"
        )
    return "\n".join(lines)

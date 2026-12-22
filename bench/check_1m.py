from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from spotlight_mini.backends.torch_backend import TorchSpotlightBackend, _build_position_ids
from spotlight_mini.prompt import encode_document_prefix
from spotlight_mini.types import Depth


def _build_needle_document(num_filler_lines: int = 160, needle_index: int = 96) -> tuple[list[str], int, str]:
    lines: list[str] = []
    for idx in range(num_filler_lines):
        lines.append(
            f"2026-12-22T10:{idx % 60:02d}:00Z INFO worker_{idx % 8} "
            f"processed routine batch job_id={10000 + idx} items={(idx * 17) % 97 + 1} status=ok"
        )
    needle = (
        "2026-12-22T10:42:17Z ERROR billing_service "
        "invoice generation failed because tax_rate_cache returned stale region code EU-WEST-9"
    )
    lines[needle_index] = needle
    query = "why did invoice generation fail in billing_service?"
    return lines, needle_index, query


def run_check(
    model: str = "qwen3.5-2b-1m",
    depth: Depth = Depth.LOW,
    device: str = "cpu",
    chunked_size: int = 1024,
    single_size: int = 16384,
    local_files_only: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    backend = TorchSpotlightBackend(
        model_id=model,
        max_depth=depth,
        device=device,
        local_files_only=local_files_only,
        prefill_chunk_size=chunked_size,
    )
    load_time_s = round(time.perf_counter() - t0, 3)

    profile = backend.profile_for_depth(depth)
    lines, needle_index, query = _build_needle_document()
    prefix_ids, _ = encode_document_prefix(backend.tokenizer, lines)

    t_chunk = time.perf_counter()
    backend.prefill_chunk_size = chunked_size
    resp_chunked = backend.score_prompt(
        lines=lines,
        queries=[query],
        profile=profile,
        subtract_neutral=True,
    )
    chunked_latency_s = round(time.perf_counter() - t_chunk, 3)

    t_single = time.perf_counter()
    backend.prefill_chunk_size = single_size
    resp_single = backend.score_prompt(
        lines=lines,
        queries=[query],
        profile=profile,
        subtract_neutral=True,
    )
    single_latency_s = round(time.perf_counter() - t_single, 3)

    scores_chunked = resp_chunked.scores[0]
    scores_single = resp_single.scores[0]
    max_score_diff = float(max(abs(a - b) for a, b in zip(scores_chunked, scores_single)))

    rank_chunked = 1 + sorted(range(len(scores_chunked)), key=lambda i: scores_chunked[i], reverse=True).index(
        needle_index
    )
    rank_single = 1 + sorted(range(len(scores_single)), key=lambda i: scores_single[i], reverse=True).index(
        needle_index
    )

    target_pos = 1_048_575
    with torch.inference_mode():
        _, rope_pos = _build_position_ids(backend._adapter, 1, 1, target_pos, backend._device)
        dummy = torch.zeros((1, 1, backend.model.config.hidden_size), dtype=backend._dtype, device=backend._device)
        cos, sin = backend.model.rotary_emb(dummy, rope_pos)
        cos_finite = bool(torch.isfinite(cos).all().item())
        sin_finite = bool(torch.isfinite(sin).all().item())

    return {
        "requested_model": model,
        "model_id": backend.model_id,
        "architecture": backend.architecture.value,
        "context_length": backend.context_length,
        "depth": depth.value,
        "stop_layer": profile.stop_layer,
        "read_layers": list(profile.read_layers),
        "device": backend.device,
        "dtype": str(backend._dtype),
        "load_time_s": load_time_s,
        "load_stats": asdict(backend.load_stats),
        "needle_test": {
            "num_lines": len(lines),
            "needle_line_index": needle_index,
            "prefix_tokens": len(prefix_ids),
            "tokens_read": resp_chunked.tokens_read,
            "chunked_prefill_chunk_size": chunked_size,
            "single_prefill_chunk_size": single_size,
            "chunked_latency_s": chunked_latency_s,
            "single_latency_s": single_latency_s,
            "max_score_diff": round(max_score_diff, 8),
            "needle_rank_chunked": rank_chunked,
            "needle_rank_single": rank_single,
            "needle_score_chunked": round(scores_chunked[needle_index], 6),
            "top_score_chunked": round(max(scores_chunked), 6),
        },
        "rope_1m_check": {
            "position": target_pos,
            "cos_finite": cos_finite,
            "sin_finite": sin_finite,
            "all_finite": cos_finite and sin_finite,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible 1M-context YaRN + chunked prefill check.")
    parser.add_argument("--model", default="qwen3.5-2b-1m", help="Preset name or HF model ID.")
    parser.add_argument("--depth", default="low", choices=[d.value for d in Depth])
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu).")
    parser.add_argument("--chunked-size", type=int, default=1024)
    parser.add_argument("--single-size", type=int, default=16384)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    result = run_check(
        model=args.model,
        depth=Depth(args.depth),
        device=args.device,
        chunked_size=args.chunked_size,
        single_size=args.single_size,
        local_files_only=args.local_files_only,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

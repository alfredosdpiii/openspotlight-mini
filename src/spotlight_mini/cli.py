from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from spotlight_mini.backends import create_backend
from spotlight_mini.bench import default_cases_path, format_benchmark_table, run_benchmark
from spotlight_mini.scoring import build_fold_plan, render_folded
from spotlight_mini.server import SpotlightServer
from spotlight_mini.types import (
    DEFAULT_MODEL_ID,
    MODEL_PRESETS,
    Depth,
    LinePooling,
    resolve_backend_depth_profile,
)

_MODEL_HELP = (
    "Hugging Face model ID, local path, or preset ("
    + ", ".join(MODEL_PRESETS)
    + ")"
)


def _read_input_lines(file_arg: str | None) -> list[str]:
    if file_arg and file_arg != "-":
        text = Path(file_arg).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    return text.splitlines()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotlight",
        description="Spotlight attention-highlighting CLI and HTTP server with 1M-context multi-model support.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the local Spotlight HTTP server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    p_serve.add_argument("--max-depth", choices=[d.value for d in Depth], default=Depth.LOW.value)
    p_serve.add_argument("--model", default=DEFAULT_MODEL_ID, help=_MODEL_HELP)
    p_serve.add_argument("--context-length", type=int, default=None, help="Target context length (enables YaRN when above native)")
    p_serve.add_argument("--prefill-chunk-size", type=int, default=4096, help="Tokens per prefix prefill chunk")
    p_serve.add_argument("--cue-mode", default="query_and_cue")
    p_serve.add_argument("--local-files-only", action="store_true")

    p_spot = sub.add_parser("spot", help="Highlight relevant lines in a file or stdin")
    p_spot.add_argument("--query", required=True)
    p_spot.add_argument("--depth", choices=[d.value for d in Depth], default=Depth.LOW.value)
    p_spot.add_argument("--pooling", choices=[p.value for p in LinePooling], default=LinePooling.TOP_K_MEAN.value)
    p_spot.add_argument("--top-k", type=int, default=3)
    p_spot.add_argument("--subtract-neutral", action="store_true")
    p_spot.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    p_spot.add_argument("--model", default=DEFAULT_MODEL_ID, help=_MODEL_HELP)
    p_spot.add_argument("--context-length", type=int, default=None, help="Target context length (enables YaRN when above native)")
    p_spot.add_argument("--prefill-chunk-size", type=int, default=4096, help="Tokens per prefix prefill chunk")
    p_spot.add_argument("--cue-mode", default="query_and_cue")
    p_spot.add_argument("--local-files-only", action="store_true")
    p_spot.add_argument("--limit", type=int, default=10, help="Number of top lines to print in text mode")
    p_spot.add_argument("--json", action="store_true", dest="as_json")
    p_spot.add_argument("file", nargs="?", default=None)

    p_fold = sub.add_parser("fold", help="Fold low-scoring lines to fit within a token budget")
    p_fold.add_argument("--query", required=True)
    p_fold.add_argument("--max-tokens", type=int, default=600)
    p_fold.add_argument("--halo", type=int, default=2)
    p_fold.add_argument("--depth", choices=[d.value for d in Depth], default=Depth.LOW.value)
    p_fold.add_argument("--pooling", choices=[p.value for p in LinePooling], default=LinePooling.TOP_K_MEAN.value)
    p_fold.add_argument("--top-k", type=int, default=3)
    p_fold.add_argument("--subtract-neutral", action="store_true")
    p_fold.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    p_fold.add_argument("--model", default=DEFAULT_MODEL_ID, help=_MODEL_HELP)
    p_fold.add_argument("--context-length", type=int, default=None, help="Target context length (enables YaRN when above native)")
    p_fold.add_argument("--prefill-chunk-size", type=int, default=4096, help="Tokens per prefix prefill chunk")
    p_fold.add_argument("--cue-mode", default="query_and_cue")
    p_fold.add_argument("--local-files-only", action="store_true")
    p_fold.add_argument("file", nargs="?", default=None)

    p_bench = sub.add_parser("bench", help="Run the live Spotlight benchmark suite")
    p_bench.add_argument("--cases", type=Path, default=default_cases_path())
    p_bench.add_argument("--out", type=Path, default=None)
    p_bench.add_argument("--depths", default="low,med,max")
    p_bench.add_argument("--pooling", choices=[p.value for p in LinePooling], default=LinePooling.TOP_K_MEAN.value)
    p_bench.add_argument("--top-k", type=int, default=3)
    p_bench.add_argument("--backend", choices=["auto", "torch", "mlx"], default="auto")
    p_bench.add_argument("--model", default=DEFAULT_MODEL_ID, help=_MODEL_HELP)
    p_bench.add_argument("--context-length", type=int, default=None, help="Target context length (enables YaRN when above native)")
    p_bench.add_argument("--prefill-chunk-size", type=int, default=4096, help="Tokens per prefix prefill chunk")
    p_bench.add_argument("--cue-mode", default="query_and_cue")
    p_bench.add_argument("--local-files-only", action="store_true")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    max_depth = Depth(args.max_depth)
    backend = create_backend(
        backend=args.backend,
        model_id=args.model,
        max_depth=max_depth,
        cue_mode=args.cue_mode,
        local_files_only=args.local_files_only,
        context_length=args.context_length,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    server = SpotlightServer((args.host, args.port), backend=backend)
    print(
        f"spotlight-mini listening on http://{args.host}:{args.port} "
        f"(backend={backend.backend_name}, device={backend.device}, layers={backend.loaded_layers})",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_spot(args: argparse.Namespace) -> int:
    lines = _read_input_lines(args.file)
    depth = Depth(args.depth)
    pooling = LinePooling(args.pooling)
    backend = create_backend(
        backend=args.backend,
        model_id=args.model,
        max_depth=depth,
        cue_mode=args.cue_mode,
        local_files_only=args.local_files_only,
        context_length=args.context_length,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    resp = backend.score_prompt(
        lines=lines,
        queries=[args.query],
        profile=resolve_backend_depth_profile(backend, depth),
        pooling=pooling,
        top_k=args.top_k,
        subtract_neutral=args.subtract_neutral,
    )
    if args.as_json:
        print(json.dumps(asdict(resp), indent=2))
        return 0

    scores = resp.scores[0] if resp.scores else []
    ranked = sorted(range(len(lines)), key=lambda i: (-scores[i], i))[: max(1, args.limit)]
    for idx in ranked:
        print(f"{idx + 1:>5d}  [{scores[idx]:.3f}]  {lines[idx]}")
    return 0


def _cmd_fold(args: argparse.Namespace) -> int:
    lines = _read_input_lines(args.file)
    depth = Depth(args.depth)
    pooling = LinePooling(args.pooling)
    backend = create_backend(
        backend=args.backend,
        model_id=args.model,
        max_depth=depth,
        cue_mode=args.cue_mode,
        local_files_only=args.local_files_only,
        context_length=args.context_length,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    resp = backend.score_prompt(
        lines=lines,
        queries=[args.query],
        profile=resolve_backend_depth_profile(backend, depth),
        pooling=pooling,
        top_k=args.top_k,
        subtract_neutral=args.subtract_neutral,
    )
    scores = resp.scores[0] if resp.scores else [0.0] * len(lines)
    segments = build_fold_plan(lines, scores, max_tokens=args.max_tokens, halo=args.halo)
    print(render_folded(lines, segments))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    depths = [Depth(item.strip()) for item in args.depths.split(",") if item.strip()]
    report = run_benchmark(
        cases_path=args.cases,
        depths=depths,
        backend_name=args.backend,
        model_id=args.model,
        pooling=LinePooling(args.pooling),
        top_k=args.top_k,
        cue_mode=args.cue_mode,
        local_files_only=args.local_files_only,
        context_length=args.context_length,
        prefill_chunk_size=args.prefill_chunk_size,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_benchmark_table(report))
    if args.out is not None:
        print(f"\nSaved full benchmark JSON to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "spot":
        return _cmd_spot(args)
    if args.command == "fold":
        return _cmd_fold(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

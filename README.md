# openspotlight-mini

`openspotlight-mini` (Python package `spotlight_mini`, CLI `spotlight`) is a standalone attention-highlighting CLI, HTTP server, and benchmark powered by truncated `Qwen/Qwen3.5-2B-Base`.

Instead of generating text, `spotlight-mini` runs a single prefill pass with zero output tokens and reads query-to-context attention directly from the full-attention layers (`3, 7, 11, 15, 19, 23`). `Qwen3.5-2B-Base` has a 262,144-token native context window and uses a 3:1 hybrid layout of GatedDeltaNet linear-attention layers and full-attention layers. At safetensors load time, `spotlight-mini` skips unused vision weights (`model.visual.*`), multi-token prediction weights (`mtp.*`), `lm_head`, and all decoder layers above the configured depth.

For full methodology, ablations, per-head diagnostics, and failure analysis, read [PAPER.md](PAPER.md).

![openspotlight-mini attention highlighting and folding demo](assets/demo.gif)

## Setup

```bash
git clone https://github.com/alfredosdpiii/openspotlight-mini.git && cd openspotlight-mini
```

### Linux with PyTorch

```bash
uv sync
uv pip install -e . --no-deps
```

### Apple Silicon Mac mini with MLX

```bash
uv sync --extra mlx
uv pip install -e . --no-deps
```

Passing `--backend auto` selects `mlx` on Apple Silicon macOS when `mlx` and `mlx-lm` are installed, and falls back to `torch` on Linux and other platforms.

## Depth profiles

The `low` profile loads only the first 12 layers and skips 472 of 632 checkpoint tensors. The `med` and `high` profiles load 16 and 20 layers respectively. Measured load figures below come from Linux CPU (`bf16`, `Qwen/Qwen3.5-2B-Base`) in [bench/results_qwen35_2b_cpu.json](bench/results_qwen35_2b_cpu.json).

| Depth | Layers loaded | Full-attention read layers | Loaded tensors | Loaded params | Skipped tensors | Measured peak RSS (Linux CPU bf16) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `low` | 12 | `[3, 7, 11]` | 160 | 1.20B (1,195,191,200) | 472 | 913.22 MB |
| `med` | 16 | `[3, 7, 11, 15]` | not measured separately | not measured separately | not measured separately | subset of `max` run |
| `high` | 20 | `[3, 7, 11, 15, 19]` | not measured separately | not measured separately | not measured separately | not measured separately |
| `max` | 24 | `[3, 7, 11, 15, 19, 23]` | 319 | 1.88B (1,881,823,040) | 313 | 4,012.96 MB |

On Apple Silicon with MLX, memory footprint is inferred to be smaller under `fp16`, `q8`, or `q4` quantization, and has not yet been measured on Mac mini hardware.

## CLI usage

Install the package to expose the `spotlight` command with four subcommands: `spot`, `fold`, `serve`, and `bench`.

```bash
# Score and print the top lines from a file or stdin
spotlight spot --query "timing attack in signature verification" --depth low --subtract-neutral src/auth.py
cat pytest.log | spotlight spot --query "why did invoice generation fail" --subtract-neutral --limit 10
cat pytest.log | spotlight spot --query "why did invoice generation fail" --subtract-neutral --json

# Fold low-scoring lines to fit inside a token budget with a neighbor halo
cat transcript.txt | spotlight fold --query "mandated network port and security" --max-tokens 600 --halo 2 --subtract-neutral

# Start the local HTTP server
spotlight serve --host 127.0.0.1 --port 8765 --backend auto --max-depth low --model Qwen/Qwen3.5-2B-Base

# Run the benchmark suite and save results as JSON
spotlight bench --depths low,med,max --out bench-results.json
```

All four subcommands accept `--backend {auto,torch,mlx}`, `--model`, `--cue-mode`, and `--local-files-only`. The `spot`, `fold`, and `bench` commands also accept `--pooling {max,top_k_mean}` and `--top-k` (default `3`).

## HTTP API

The server exposes two endpoints.

### `GET /health`

Returns server status, active backend name, device, model ID, and loaded layer count.

```bash
curl -s http://127.0.0.1:8765/health
```

### `POST /v1/spotlight`

Scores one or more queries against a list of document lines and returns per-query normalized line scores in `[0.0, 1.0]`.

Request fields:

- `lines` (required): non-empty list of document line strings.
- `queries` (required): non-empty list of query strings.
- `depth` (optional, default `"low"`): one of `"low"`, `"med"`, `"high"`, or `"max"`. Requests above the server's loaded layer count return HTTP 400.
- `pooling` (optional, default `"top_k_mean"`): `"top_k_mean"` or `"max"`.
- `top_k` (optional, default `3`): integer `>= 1` used by `top_k_mean`.
- `subtract_neutral` (optional, default `false`): subtract attention from the neutral query `"general overview of the document"`.
- `head_weights` (optional, default `null`): map from layer index string to per-head float weight list.

```bash
curl -s -X POST http://127.0.0.1:8765/v1/spotlight   -H "Content-Type: application/json"   -d '{
    "lines": ["import os", "def verify_token(tok, sig): return tok == sig"],
    "queries": ["timing vulnerability checking signatures"],
    "depth": "low",
    "pooling": "top_k_mean",
    "top_k": 3,
    "subtract_neutral": true
  }'
```

The JSON response contains `scores`, `tokens_read`, `layers_run`, `read_layers`, `latency_ms`, `backend`, and `model`.

## Benchmark results

### 14-case evaluation suite

All numbers below are measured on a Linux CPU (`bf16`, `Qwen/Qwen3.5-2B-Base`, mean 777.1 tokens per case) across 14 multi-line cases in [bench/eval_cases.json](bench/eval_cases.json) and saved in [bench/results_qwen35_2b_cpu.json](bench/results_qwen35_2b_cpu.json). Throughput (`tok/s`) is total tokens read divided by total latency across all 14 cases.

| Method | ROC-AUC | Semantic AUC | Lexical AUC | Top-5 hit | Recall@5 | Mean latency (ms) | Throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `head_tail` | 0.4953 | 0.4416 | 0.6293 | 0.2143 | 0.0714 | 0.0 | not applicable |
| `bm25` | 0.6199 | 0.5775 | 0.7261 | 0.4286 | 0.3214 | 0.0 | not applicable |
| `low` (12L) raw | 0.7983 | 0.7525 | 0.9128 | 0.5714 | 0.3571 | 1,277.6 | 608.2 |
| `low` (12L) neutral-sub | 0.8579 | 0.8279 | 0.9327 | 0.6429 | 0.5000 | 1,375.9 | 564.8 |
| `low` (12L) LOOCV heads | 0.8860 | 0.8674 | 0.9325 | 0.6429 | 0.4762 | 1,375.9 | 564.8 |
| `med` (16L) raw | 0.8007 | 0.7580 | 0.9076 | 0.5714 | 0.3929 | 2,189.5 | 354.9 |
| `med` (16L) neutral-sub | 0.8684 | 0.8434 | 0.9309 | 0.7143 | 0.5476 | 2,360.7 | 329.2 |
| `med` (16L) LOOCV heads | 0.8964 | 0.8818 | 0.9329 | 0.7857 | 0.5952 | 2,360.7 | 329.2 |
| `max` (24L) raw | 0.7891 | 0.7432 | 0.9038 | 0.5714 | 0.3571 | 4,419.1 | 175.8 |
| `max` (24L) neutral-sub | 0.8654 | 0.8397 | 0.9298 | 0.7857 | 0.5952 | 4,526.5 | 171.7 |
| `max` (24L) LOOCV heads | 0.8847 | 0.8693 | 0.9233 | 0.7857 | 0.5952 | 4,526.5 | 171.7 |

### Anonymized coding-agent tool outputs

To test folding on real coding-agent transcripts, we ran `low` depth with `subtract_neutral=True` on four queries over three anonymized tool outputs on Linux CPU (`bf16`, 0.475 s model load).

| Anonymized tool output | Lines | Tokens read | Latency (ms) | Throughput (tok/s) | Fold budget (est. tokens) | Kept lines | Compression | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Daemon service log and git history | 137 | 4,057 | 10,988.41 | 369.2 | 300 | 10 | 91.4% | Top-1 hit; BM25 missed with CLI help text |
| Daemon state dump and traceback (query 1) | 170 | 3,038 | 8,298.65 | 366.1 | 250 | 11 | 89.8% | Partial hit: ranked one banned-author log line #1 (1.000), but ranked the unlabeled 5-entry dict #6 (0.330) behind skipBots (#2) |
| Daemon state dump and traceback (query 2) | 170 | 3,037 | 9,157.13 | 331.7 | 250 | 8 | 89.8% | Top-1 hit on `RuntimeError` line; BM25 ranked doc comment first |
| GitHub JSON and Rust source excerpt | 143 | 1,888 | 6,267.22 | 301.2 | 300 | 22 | 82.3% | Top-1 hit on timestamp comparison line |

## Engineering highlights

- **`O(H * C * N)` attention extraction.** Both backends compute query-to-prefix logits only for the `C` cue tokens against the `N` prefix keys across `H` heads, avoiding an `N x N` attention matrix and keeping attention capture linear in document length.
- **Sink-aware softmax masking.** Softmax runs over the full causal prefix including BOS and framing tokens so attention sinks stay in the denominator, and unmapped tokens are zeroed afterward before line pooling.
- **Shared prefix cache reuse.** In the PyTorch backend, `DynamicCache` prefills the document once and clones the cached prefix state per query and neutral query, keeping `subtract_neutral=True` within 98 to 171 ms of single-query latency on CPU.
- **Upstream `mlx-lm` Qwen3.5 parity.** The MLX backend matches `ml-explore/mlx-lm` module paths (`Qwen3_5TextModel`, `TextModelArgs`), transposes Hugging Face `conv1d.weight` tensors with `moveaxis(2, 1)`, applies the `+1.0` RMSNorm weight offset only to `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, and `norm` (excluding `linear_attn.norm` which uses `Qwen3NextRMSNormGated`), preserves `linear_attn.A_log` in `float32`, and dispatches `ssm_mask` to linear layers and `fa_mask` to full-attention layers.

## Testing

The test suite contains 27 tests covering core scoring math, `TokenLineMap` alignment, fold planning, CLI and HTTP endpoints, PyTorch selective loading and prefix-cache equivalence, fake-MLX contract parity, and a deterministic 10,000-operation stateful property fuzzer across 50 seeds.

```bash
.venv/bin/pytest -v
```

## License

MIT. See [LICENSE](LICENSE).

# openspotlight-mini

`openspotlight-mini` (Python package `spotlight_mini`, CLI `spotlight`) is a standalone attention-highlighting CLI, HTTP server, and benchmark with multi-model 1M-context support.

Instead of generating text, `spotlight-mini` runs a single prefill pass with zero output tokens and reads query-to-context attention directly from selected full-attention layers. It supports `Qwen3.5` hybrid models (`qwen3_5_text`), `Qwen4` MoE and dense hybrid models (`qwen4_moe_text`, `qwen4_text`), `Qwen2.5-1M` models (`qwen2`), and `Qwen3` models (`qwen3`). At safetensors load time, `spotlight-mini` uses index-aware partial shard selection to download and load only the shards required for the requested depth, skipping unused vision weights (`model.visual.*`), multi-token prediction weights (`mtp.*`), `lm_head`, and decoder layers above the configured depth (and assembling sharded Qwen4 PLE `ngram_embedding` tables on CPU).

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

Passing `--backend auto` is model-aware: it selects `mlx` on Apple Silicon macOS (when `mlx` and `mlx-lm` are installed) for `qwen3_5_text` models, and selects `torch` for other architectures (`qwen4_moe_text`, `qwen4_text`, `qwen2`, `qwen3`) as well as Linux and other platforms.

## Model presets and 1M context

Pass a preset name or any compatible Hugging Face model ID to `--model`. Setting `--context-length` above a model's native `max_position_embeddings` enables YaRN rotary scaling.

| Preset | Model ID | Architecture | Target context |
| --- | --- | --- | ---: |
| `qwen3.5-2b` | `Qwen/Qwen3.5-2B-Base` | `qwen3_5_text` | Native (262,144) |
| `qwen3.5-2b-1m` | `Qwen/Qwen3.5-2B-Base` | `qwen3_5_text` | 1,048,576 (YaRN 4x) |
| `qwen3.5-4b-1m` | `Qwen/Qwen3.5-4B-Base` | `qwen3_5_text` | 1,048,576 (YaRN 4x) |
| `qwen3.5-9b-1m` | `Qwen/Qwen3.5-9B-Base` | `qwen3_5_text` | 1,048,576 (YaRN 4x) |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | `qwen4_moe_text` | Native (1,048,576) |
| `qwen4-35b-a3b-1m` | `Qwen/Qwen4-35B-A3B` | `qwen4_moe_text` | 1,048,576 |
| `qwen2.5-7b-1m` | `Qwen/Qwen2.5-7B-Instruct-1M` | `qwen2` | 1,010,000 |
| `qwen2.5-14b-1m` | `Qwen/Qwen2.5-14B-Instruct-1M` | `qwen2` | 1,010,000 |

When a checkpoint ships a `model.safetensors.index.json`, `spotlight-mini` downloads only the shards containing tensors needed up to the requested depth. For example, at `low` depth, `Qwen/Qwen4-35B-A3B` downloads `24/33` shards (`28/33` at `med`, `32/33` at `high`, `33/33` at `max`), `Qwen2.5-7B-Instruct-1M` downloads `2/4` shards, and `Qwen2.5-14B-Instruct-1M` downloads `4/8` shards.

## Depth profiles

Depth profiles (`low`, `med`, `high`, `max`) are computed dynamically from each model's `config.json`:

- **Hybrid models (`qwen3_5_text`, `qwen4_moe_text`, `qwen4_text`):** `low`, `med`, `high`, and `max` take `1/2`, `2/3`, `5/6`, and `1/1` of the model's full-attention layers, stopping right after the last selected full-attention layer. For 24-layer `Qwen/Qwen3.5-2B-Base`, this yields 12, 16, 20, and 24 layers with read layers `[3, 7, 11]`, `[3, 7, 11, 15]`, `[3, 7, 11, 15, 19]`, and `[3, 7, 11, 15, 19, 23]`. For 40-layer `Qwen/Qwen4-35B-A3B` (10 full-attention layers), `low` stops at 20 layers with read layers `[3, 7, 11, 15, 19]`.
- **Full-attention models (`qwen2`, `qwen3`):** `low`, `med`, `high`, and `max` stop at 50%, 67%, 83%, and 100% of decoder layers and read attention from an evenly spaced band in the upper two-thirds of the loaded stack (3 to 6 read layers, always including the stop layer).

Measured load figures below come from Linux CPU (`bf16`, `Qwen/Qwen3.5-2B-Base`) in [bench/results_qwen35_2b_cpu.json](bench/results_qwen35_2b_cpu.json).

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

# Run with a 1M preset and bounded chunked prefix prefill
spotlight spot --model qwen3.5-2b-1m --prefill-chunk-size 4096 --query "needle key" long_log.txt

# Fold low-scoring lines to fit inside a token budget with a neighbor halo
cat transcript.txt | spotlight fold --query "mandated network port and security" --max-tokens 600 --halo 2 --subtract-neutral

# Start the local HTTP server
spotlight serve --host 127.0.0.1 --port 8765 --backend auto --max-depth low --model qwen3.5-2b-1m

# Run the benchmark suite and save results as JSON
spotlight bench --depths low,med,max --out bench-results.json
```

All four subcommands accept `--backend {auto,torch,mlx}`, `--model` (preset or HF ID), `--context-length`, `--prefill-chunk-size` (default `4096`), `--cue-mode`, and `--local-files-only`. The `spot`, `fold`, and `bench` commands also accept `--pooling {max,top_k_mean}` and `--top-k` (default `3`).

## HTTP API

The server exposes two endpoints.

### `GET /health`

Returns server status, active backend name, device, model ID, loaded layer count, `architecture`, `context_length`, and `load_stats` (including `loaded_shards` and `total_shards` when available).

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

Prompts exceeding the loaded model's effective `context_length` return HTTP `400` with a JSON `error` field explaining the token count and `--context-length` option.

```bash
curl -s -X POST http://127.0.0.1:8765/v1/spotlight \
  -H "Content-Type: application/json" \
  -d '{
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

Enabling YaRN 4x 1M scaling (`qwen3.5-2b-1m`, saved in [bench/results_qwen35_2b_1m_14cases_cpu.json](bench/results_qwen35_2b_1m_14cases_cpu.json)) preserves short-context accuracy across all three depths compared to native 262k ([bench/results_qwen35_2b_cpu.json](bench/results_qwen35_2b_cpu.json)):

| Depth | 262k neutral-sub AUC | 1M neutral-sub AUC | 262k LOOCV AUC | 1M LOOCV AUC |
| --- | ---: | ---: | ---: | ---: |
| `low` (12L) | 0.8579 | 0.8570 | 0.8860 | 0.8997 |
| `med` (16L) | 0.8684 | 0.8779 | 0.8964 | 0.8982 |
| `max` (24L) | 0.8654 | 0.8731 | 0.8847 | 0.8927 |

### 4-dataset real-world evaluation suite (38 cases)

To test line-level evidence localization on public long-context benchmarks, [bench/build_eval_datasets.py](bench/build_eval_datasets.py) builds a deterministic 38-case suite ([bench/eval_4datasets_cpu.json](bench/eval_4datasets_cpu.json)) from four Hugging Face datasets: `princeton-nlp/SWE-bench_Verified` (n=10), `openai/mrcr` (n=4), `tianyang/repobench_python_v1.1` (n=12), and `allenai/qasper` (n=12). Regenerate it with:

```bash
pip install -e ".[eval]"
python bench/build_eval_datasets.py --out bench/eval_4datasets_cpu.json
```

All results below were measured on Linux CPU (`bfloat16` for Qwen models) and saved in [bench/results_4ds_qwen35_2b_262k_low.json](bench/results_4ds_qwen35_2b_262k_low.json), [bench/results_4ds_qwen35_2b_1m_low.json](bench/results_4ds_qwen35_2b_1m_low.json), [bench/results_4ds_qwen35_2b_1m_med.json](bench/results_4ds_qwen35_2b_1m_med.json), [bench/results_4ds_qwen35_4b_1m_low.json](bench/results_4ds_qwen35_4b_1m_low.json), [bench/results_4ds_qwen35_4b_1m_med.json](bench/results_4ds_qwen35_4b_1m_med.json), [bench/results_4ds_reranker_minilm.json](bench/results_4ds_reranker_minilm.json), and [bench/results_4ds_reranker_qwen3_06b.json](bench/results_4ds_reranker_qwen3_06b.json).

| Method | Overall AUC | Top-5 hit | Recall@5 | Mean latency (s) | Peak RSS (GB) | SWE-bench AUC | MRCR AUC | RepoBench-R AUC | QASPER AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `head_tail` | 0.5255 | 0.2368 | 0.1037 | 0.00 | n/a | 0.4885 | 0.6639 | 0.6329 | 0.4028 |
| `bm25` | 0.6123 | 0.3684 | 0.1397 | 0.00 | n/a | 0.6601 | 0.4700 | 0.5577 | 0.6744 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (1-line) | 0.6015 | 0.4737 | 0.2494 | 5.91 | n/a | 0.6127 | 0.7370 | 0.4788 | 0.6698 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (5-line) | 0.6630 | 0.4211 | 0.2539 | 1.67 | n/a | 0.6820 | 0.7608 | 0.6079 | 0.6698 |
| `Qwen/Qwen3-Reranker-0.6B` (8-line, `max_length=512`) | 0.6646 | 0.3947 | 0.2358 | 34.45 | 3.30 | 0.6337 | 0.8760 | 0.6281 | 0.6564 |
| `qwen3.5-2b` (262k, `low`, neutral-sub) | 0.6809 | 0.4737 | 0.2929 | 10.29 | 3.60 | 0.7406 | 0.6305 | 0.6110 | 0.7178 |
| `qwen3.5-2b` (262k, `low`, LOOCV heads) | 0.6796 | 0.4211 | 0.2585 | 10.29 | 3.60 | 0.7399 | 0.6897 | 0.5987 | 0.7068 |
| `qwen3.5-2b-1m` (`low`, neutral-sub) | 0.6920 | 0.4737 | 0.2929 | 12.24 | 3.32 | 0.7499 | 0.6611 | 0.6106 | 0.7355 |
| `qwen3.5-2b-1m` (`low`, LOOCV heads) | 0.6888 | 0.4737 | 0.2741 | 12.24 | 3.32 | 0.7519 | 0.7177 | 0.5956 | 0.7198 |
| `qwen3.5-4b-1m` (`low`, neutral-sub) | 0.6781 | 0.5000 | 0.2797 | 25.56 | 6.99 | 0.7238 | 0.6514 | 0.6121 | 0.7149 |
| `qwen3.5-4b-1m` (`low`, LOOCV heads) | 0.6927 | 0.6053 | 0.3234 | 25.56 | 6.99 | 0.7414 | 0.7144 | 0.6031 | 0.7345 |
| `qwen3.5-2b-1m` (`med`, neutral-sub) | 0.6889 | 0.5000 | 0.2951 | 8.10 | 4.40 | 0.7471 | 0.7034 | 0.6009 | 0.7236 |
| `qwen3.5-2b-1m` (`med`, LOOCV heads) | 0.6856 | 0.4737 | 0.2799 | 8.10 | 4.40 | 0.7585 | 0.7669 | 0.5821 | 0.7014 |
| `qwen3.5-4b-1m` (`med`, neutral-sub) | 0.6744 | 0.5526 | 0.2789 | 33.78 | 10.61 | 0.7097 | 0.6664 | 0.6106 | 0.7115 |
| `qwen3.5-4b-1m` (`med`, LOOCV heads) | 0.6907 | 0.5526 | 0.2791 | 33.78 | 10.61 | 0.7215 | 0.7163 | 0.5984 | 0.7489 |

The `med` runs executed solo on CPU while the earlier `low` runs overlapped on CPU, so `qwen3.5-2b-1m` `med` (`8.10 s`) reflects uncontended CPU latency rather than being faster per layer. `low` remains the default for overall AUC and RAM, while `med` improves long-range needle retrieval on `qwen3.5-2b-1m` (MRCR LOOCV `0.7669`, SWE-bench LOOCV `0.7585`) and QASPER LOOCV on `qwen3.5-4b-1m` (`0.7489`) at higher memory (`4.40 GB` and `10.61 GB` peak RSS).

Reranker baselines score independent chunks rather than full-document context: `Qwen/Qwen3-Reranker-0.6B` uses 8-line chunks for code and MRCR and 1-paragraph chunks for QASPER with `max_length=512`, capping queries at 600 characters and chunks at 1,200 characters. MiniLM evaluates 1-line and 5-line chunks on code and MRCR and 1-paragraph chunks on QASPER.

### Live 1M-context check (`qwen3.5-2b-1m`)

Reproducible check via [bench/check_1m.py](bench/check_1m.py), saved in [bench/results_qwen35_2b_1m_cpu.json](bench/results_qwen35_2b_1m_cpu.json) (Linux CPU, `bfloat16`, `qwen3.5-2b-1m`, YaRN 4x, `1,048,576` context):

- Truncated 12-layer (`low`) load completed in `2.118 s` (160 loaded tensors, 1,195,191,200 params, 472 skipped tensors).
- On a 6,886-token multi-chunk needle test (6,865 prefix tokens across 160 lines), `prefill_chunk_size=1024` ran in `68.921 s` vs `84.641 s` for `prefill_chunk_size=16384`, with max score diff `0.000000` and the needle ranked `#1` (`1.000000`) in both runs.
- Rotary embeddings (`cos` and `sin`) remained finite at position `1,048,575`.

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
- **Chunked prefix prefill and cache reuse.** Both backends prefill the document in `--prefill-chunk-size` chunks once and clone the cached prefix state per query and neutral query (`DynamicCache` in PyTorch; `KVCache` + `ArraysCache` in MLX), keeping `subtract_neutral=True` within 98 to 171 ms of single-query latency on CPU.
- **Index-aware partial shard loading.** When a safetensors index is present, both backends fetch and read only the shards containing weights for layers `0..stop_layer-1`, and the PyTorch backend reassembles sharded Qwen4 PLE `ngram_embedding` tables on CPU.
- **Upstream `mlx-lm` Qwen3.5 parity.** The MLX backend uses upstream `mlx_lm.models.qwen3_5.model.Qwen3_5TextModel` with HF-to-MLX Conv1d transposition, `(1 + weight)` RMSNorm offset, `q_proj` gate splitting, chunked prefix prefill with `KVCache`/`ArraysCache` reuse, and causal attention capture on full-attention layers.

## Testing

The test suite contains 56 tests covering core scoring math, `TokenLineMap` alignment, fold planning, CLI and HTTP endpoints, dynamic multi-model depth profiles (including `Qwen4` MoE/dense and cached `Qwen/Qwen4-35B-A3B` 24/33 shard selection), YaRN 1M RoPE scaling, PyTorch selective loading (including sharded CPU `ngram_embedding` assembly and PLE single-execution checks), model-aware `--backend auto` routing, fake-MLX chunked prefix-cache equivalence and overflow checks, the 4-dataset eval builder (`tests/test_eval_datasets.py`), and a deterministic 10,000-operation stateful property fuzzer across 50 seeds.

```bash
.venv/bin/pytest -v
```

## License

MIT. See [LICENSE](LICENSE).

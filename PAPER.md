# OpenSpotlight-mini: truncated prefill attention highlighting on hybrid linear-full attention models

## Abstract

Coding agents routinely ingest multi-kilobyte tool outputs, test logs, stack traces, and source files where only a few lines answer the active question. Generating extractive summaries with an autoregressive model adds decode latency and risks hallucinating file paths or error text. `openspotlight-mini` (package `spotlight_mini`) avoids generation completely. It runs a single truncated prefill pass of `Qwen/Qwen3.5-2B-Base`, produces zero output tokens, and extracts query-to-context attention directly from the model's full-attention layers in `O(H * C * N)` time and memory without materializing an `N x N` attention matrix.

On a 14-case coding-agent evaluation suite (`bench/eval_cases.json`, measured on Linux CPU in `bf16`), truncated 12-layer loading (`low`) skips 472 of 632 checkpoint tensors, reduces peak RSS from 4,012.96 MB to 913.22 MB, and loads in 0.407 s. With neutral-query subtraction, `low` reaches 0.8579 ROC-AUC (0.8279 semantic, 0.9327 lexical) at 564.8 tok/s, compared to 0.6199 ROC-AUC for BM25 and 0.4953 for head-tail truncation. Leave-one-out head calibration raises `med` (16 layers) to 0.8964 ROC-AUC and 0.7857 Top-5 hit. On four queries over anonymized real coding-agent tool outputs (137 to 170 lines, 1,888 to 4,057 tokens), budget-constrained halo folding reduces token counts by 82.3% to 91.4% while scoring Top-1 hits on three of four queries and exposing a clear failure mode on an unlabeled 5-entry dictionary.

## 1. Motivation

Three practical problems limit how coding agents handle large tool outputs:

1. **Head-tail truncation discards buried evidence.** Compiler errors, test failures, and architectural constraints often sit in the middle of a log or transcript.
2. **Lexical rankers miss semantic queries.** BM25 fails when the query describes a symptom or concept ("timing attack", "deadlock lock order", "mandated network port") that does not share exact identifiers with the target line.
3. **Generative compression is slow and lossy.** Running a language model to rewrite or copy lines requires autoregressive decoding, costs output tokens, and can silently alter quotes, line numbers, or identifiers.

Attention highlighting treats the base model as a single-pass relevance scorer. Every line in the folded output stays verbatim from the original document, and zero tokens are decoded.

## 2. Model geometry and truncated loading

`spotlight-mini` targets `Qwen/Qwen3.5-2B-Base`. Its text backbone uses a 3:1 hybrid architecture (`full_attention_interval = 4`) across 24 decoder layers:

- **Hidden size.** 2,048 (`intermediate_size = 6,144`, `vocab_size = 248,320`, `tie_word_embeddings = true`).
- **Native context window.** 262,144 tokens (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`, interleaved mRoPE sections `[11, 11, 10]`).
- **Linear-attention layers (18 of 24).** indices `0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22`. Each GatedDeltaNet layer has 16 key heads, 16 value heads, key and value head dimension 128, and causal `conv1d` kernel width 4.
- **Full-attention layers (6 of 24).** indices `3, 7, 11, 15, 19, 23`. Each full-attention layer uses grouped-query attention (GQA) with 8 query heads, 2 key-value heads (4:1 group ratio), head dimension 256, QK RMSNorm, and a gated Q projection (`q_proj` outputs twice the query dimension, split into `q_raw` and `gate`).

Because `spotlight-mini` never computes next-token logits and never inspects images, it filters safetensors keys before allocating or copying weights into memory. It drops all vision tensors (`model.visual.*`, `vision_tower.*`), multi-token prediction heads (`mtp.*`), `lm_head`, and every decoder layer with index `>= stop_layer`.

| Depth | `stop_layer` | Full-attention `read_layers` | Loaded tensors | Loaded parameters | Skipped tensors (visual / mtp / upper / other) | Measured load time (Linux CPU) | Measured peak RSS (Linux CPU bf16) |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `low` | 12 | `[3, 7, 11]` | 160 | 1,195,191,200 (1.20B) | 472 (297 / 15 / 159 / 1) | 0.407 s | 913.22 MB |
| `med` | 16 | `[3, 7, 11, 15]` | not measured separately | not measured separately | not measured separately | subset of `max` | subset of `max` |
| `high` | 20 | `[3, 7, 11, 15, 19]` | not measured separately | not measured separately | not measured separately | not measured | not measured |
| `max` | 24 | `[3, 7, 11, 15, 19, 23]` | 319 | 1,881,823,040 (1.88B) | 313 (297 / 15 / 0 / 1) | not timed separately | 4,012.96 MB |

The `low` load stats come from the dedicated truncated-load benchmark in `bench/results_qwen35_2b_cpu.json` (`truncated_low_load`), while the `max` load stats come from the full 24-layer load in the same file (`load_stats` and `peak_rss_mb`). Both backends also truncate `num_hidden_layers` and `layer_types` in the model config before instantiating the decoder stack so unused layers are never constructed.

## 3. Method

### 3.1 Prompt framing and exact character-offset `TokenLineMap`

`Qwen/Qwen3.5-2B-Base` is a completion model, not an instruction-tuned chat model. `spotlight_mini.prompt` formats each input as a deterministic document prefix followed by a query-and-cue suffix:

```text
Document:
<line 0>
<line 1>
...
<line M-1>

Query: <query>
Relevant lines from the document:
```

`build_document_prefix` records the exact half-open character span `(start, end)` of every line inside the prefix string (excluding the `"Document:\n"` header and trailing newline delimiters). `encode_document_prefix` tokenizes the prefix with `return_offsets_mapping=True` and passes the offsets to `align_offsets_to_lines`.

Tokens with zero width (such as BOS), tokens inside the `"Document:\n"` header, newline-only tokens, and all tokens at or after `doc_token_end` map to `None`. When a subword token spans a line boundary, `align_offsets_to_lines` assigns it to the line with the largest character overlap (breaking ties in favor of the earlier line). This guarantees that framing tokens and query tokens can never leak into line scores.

### 3.2 `O(H * C * N)` cue-to-prefix attention extraction

Standard eager attention materializes an `(H, T, T)` score matrix over the full sequence length `T = N + S`. `spotlight-mini` avoids this completely. At each layer `l` in `profile.read_layers`:

1. Normalize the layer input hidden state with `layer.input_layernorm`.
2. Project `q_proj` and split the gated Qwen3.5 projection into `(q_raw, gate)`, discarding `gate` for scoring.
3. Apply `q_norm` and `k_norm`, then apply rotary embeddings (`rope` / mRoPE) to `q` and `k`.
4. Expand `k` from `num_key_value_heads = 2` to `num_attention_heads = 8` via GQA repetition.
5. Slice `q` only at the `C` cue token positions (`cue_positions`) and compute `logits = (q_cue @ k^T) * scale` in `float32`.
6. Apply causal masking (`key_pos > cue_pos` set to `-inf`).

The resulting tensor has shape `(H, C, T)` instead of `(H, T, T)`. Because `C` is the small cue length (typically 5 to 25 tokens), memory and compute for extraction scale linearly with document length `N`. At `layer_idx == profile.stop_layer - 1`, the forward loop breaks immediately after capturing logits and skips the remaining feed-forward block and all higher layers.

### 3.3 Sink-aware softmax masking

Transformer attention heads place large probability mass on BOS and initial framing tokens ("attention sinks"). Masking sinks out *before* softmax would redistribute sink probability mass onto unrelated document tokens and inflate noise on queries with no strong match.

`softmax_and_mask_prefix` computes a numerically stable `float64` softmax over the entire causal prefix (retaining BOS and `"Document:\n"` in the denominator), and only then zeros out all positions where `TokenLineMap.token_to_line[idx]` is `None` or `idx >= doc_token_end`.

### 3.4 Line pooling and score normalization

Given per-layer, per-head attention probabilities of shape `(L, H, C, N)`:

1. Average across the `C` cue tokens to get `(L, H, N)`.
2. Clamp non-finite and negative values to `0.0`.
3. Optionally subtract the neutral-query attention tensor (Section 3.5).
4. Combine `(L, H)` using uniform mean across all read layers and heads, or weighted sum if `head_weights` is provided.
5. Pool token scores within each document line using either `max` or `top_k_mean` (default `k = 3`, averaging the top `min(k, line_tokens)` token scores in the line).
6. Scale all line scores linearly into `[0.0, 1.0]` by dividing by the maximum line score (`normalize_scores`). An all-zero input remains all-zero.

`top_k_mean` with `k = 3` prevents a single high-attention punctuation or stopword token from dominating a line while staying sensitive to short key phrases inside long lines.

### 3.5 Neutral-query subtraction and shared prefix cache reuse

Raw attention has structural bias toward document starts, rare formatting tokens, and repetitive syntax regardless of the query. Enabling `subtract_neutral=True` runs a reference query (`NEUTRAL_QUERY = "general overview of the document"`) over the same document prefix and computes:

```text
A_clean = max(A_query - A_neutral, 0)
```

In `TorchQwen35Backend`, scoring multiple queries or enabling neutral subtraction does not re-prefill the document. `_prefill_prefix` runs the document prefix once through layers `0 .. stop_layer - 1`, storing the hybrid KV and linear-recurrent state in a `DynamicCache` along with the prefix key tensors for each read layer. Each suffix (the neutral query and each user query) runs against a deep-copied `DynamicCache` via `_run_suffix_with_cache`, computing only the short suffix tokens and concatenating suffix keys with cached prefix keys. On CPU, this keeps `subtract_neutral=True` within 98.3 to 171.2 ms of single-query latency (Section 5.5).

### 3.6 Leave-one-out per-head calibration

Not all full-attention heads retrieve query-relevant context equally well. To measure the upside of head selection without in-sample leakage, `bench.py` (`_compute_loocv_head_weights`) evaluates leave-one-out cross-validation (LOOCV) across the 14 benchmark cases. For each held-out case `i`:

1. Compute each `(layer, head)` pair's mean neutral-subtracted ROC-AUC across the remaining 13 cases.
2. Compute `excess = max(mean_auc - 0.55, 0.0)`.
3. Keep the top 35% of heads (`top_fraction = 0.35`) by `excess` and assign weight `excess^2` (setting the rest to `0.0`).
4. Score held-out case `i` with those out-of-sample head weights.

### 3.7 Budget-constrained halo folding

`build_fold_plan` converts normalized line scores into an ordered list of `Keep(start_line, end_line)` and `Fold(start_line, end_line, max_score)` segments that fit within `max_tokens`:

1. Estimate per-line token cost deterministically (`max(1, (len(line) + 3) // 4)` or caller-supplied `token_counts`).
2. Rank lines by descending score (breaking ties by ascending line index).
3. For each ranked center line, attempt to include the center line and its symmetric neighbor halo (`center - d`, `center + d` for `d = 1 .. halo`) while remaining within `max_tokens`.
4. Merge contiguous kept lines into `Keep` spans and contiguous dropped lines into `Fold` spans, preserving original document order.

`render_folded` prints kept lines verbatim and replaces each `Fold` span with `... [folded lines A-B] ...` using 1-indexed line numbers.

## 4. Dual-backend systems engineering

`spotlight-mini` supports two backends behind a single `AttentionBackend` protocol (`select_backend_name("auto")` picks `mlx` on Apple Silicon macOS when installed and `torch` otherwise).

### 4.1 PyTorch backend (`TorchQwen35Backend`)

The PyTorch backend targets Linux CPUs and CUDA/MPS GPUs:

- **Selective safetensors loading.** reads only kept keys via `safetensors.safe_open`, strips the `model.language_model.` wrapper prefix, and loads into a truncated `Qwen3_5TextModel` (`Qwen3_5TextConfig` with `num_hidden_layers = stop_layer`).
- **mRoPE position IDs.** constructs 3D `(3, 1, seq_len)` position IDs for `Qwen3_5TextModel.rotary_emb`, matching the multimodal base model's rotary contract even when running text-only.
- **Prefix cache reuse.** prefills the document prefix once into `DynamicCache` when `len(queries) > 1` or `subtract_neutral=True`, cloning the cache per suffix so queries cannot mutate shared state.
- **Exact early exit.** stops the layer loop at `profile.stop_layer - 1` right after extracting `q_cue @ k^T`.

### 4.2 MLX Apple Silicon backend (`MlxQwen35Backend`)

`MlxQwen35Backend` targets Apple Silicon (such as a Mac mini) with `fp16`, `q8`, or `q4` weights. During development, auditing upstream `ml-explore/mlx-lm` Qwen3.5 implementation exposed five exact weight and runtime contract requirements that `mlx_backend.py` enforces and `tests/test_mlx_helpers.py` verifies against a fake MLX model:

1. **Upstream module paths.** `Qwen3_5TextModel` lives at `mlx_lm.models.qwen3_5.model` and `TextModelArgs` at `mlx_lm.models.qwen3_5.config`, while mask builders live at `mlx_lm.layers.attention.create_attention_mask` and `mlx_lm.layers.recurrent.create_ssm_mask`.
2. **Hugging Face `conv1d.weight` transpose.** Raw Hugging Face checkpoints store GatedDeltaNet `conv1d.weight` with kernel width on axis 2, whereas MLX expects kernel width on axis 1. `sanitize_mlx_weights` detects raw HF checkpoints via `conv1d.weight.shape[-1] != 1` and applies `moveaxis(2, 1)`. Pre-converted `mlx-community` checkpoints already satisfy `shape[-1] == 1` and skip the transpose automatically.
3. **Selective `+1.0` RMSNorm offset.** Hugging Face Qwen3.5 checkpoints store zero-centered RMSNorm weights (`w_hf = w - 1`) for `input_layernorm.weight`, `post_attention_layernorm.weight`, `q_norm.weight`, `k_norm.weight`, and `norm.weight`, so `sanitize_mlx_weights` adds `1.0` to those keys when loading from Hugging Face. `linear_attn.norm.weight` uses `Qwen3NextRMSNormGated` with standard unit-centered weights and must *not* receive the `+1.0` offset.
4. **`linear_attn.A_log` `float32` retention.** When casting loaded weights to `fp16`, `mlx_backend.py` keeps keys ending in `A_log` in `float32` so the GatedDeltaNet decay parameter does not suffer half-precision underflow or step-size distortion.
5. **Dual mask dispatch (`ssm_mask` vs `fa_mask`).** Each decoder layer exposes `layer.is_linear`. The forward loop passes `ssm_mask` to linear GatedDeltaNet layers and `fa_mask` to full-attention layers, matching `Qwen3_5TextModel.__call__`.

After sanitization, `MlxQwen35Backend` validates the flattened parameter key set against `self.model.parameters()` and raises `RuntimeError` on any unexpected key or any missing key other than the intentionally omitted final `norm.weight`.

## 5. Evaluation and ablations

All quantitative measurements in Sections 5.1 through 5.6 were collected on a Linux CPU (`bf16`, no GPU) using `Qwen/Qwen3.5-2B-Base`. Apple Silicon Metal numbers are not yet measured and are not extrapolated here.

### 5.1 14-case benchmark results

The evaluation suite (`bench/eval_cases.json`) contains 14 multi-line documents (39 to 80 lines, mean 777.1 tokens read per case), split into 10 semantic cases where the query does not share exact target keywords and 4 lexical cases (test logs and stack traces). Results from `bench/results_qwen35_2b_cpu.json`:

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

Three findings stand out:

- Neutral-query subtraction adds `+0.0596` ROC-AUC at `low`, `+0.0677` at `med`, and `+0.0763` at `max`, with almost all of the gain on semantic cases (`+0.0754` to `+0.0965`).
- Running all 24 layers (`max`) is slower than `med` by 1.92x (`4,526.5` ms vs `2,360.7` ms) and scores lower in both raw (`0.7891` vs `0.8007`) and LOOCV (`0.8847` vs `0.8964`) ROC-AUC.
- Truncated `low` (12 layers) captures 98.8% of `med`'s neutral-subtracted ROC-AUC (`0.8579` vs `0.8684`) at 1.72x higher throughput (`564.8` vs `329.2` tok/s) and less than one quarter of the peak memory of `max`.

### 5.2 Category-level breakdown

Mean ROC-AUC (and Top-5 hit rate) across the six document categories from `bench/results_qwen35_2b_cpu.json`:

| Category (cases) | `head_tail` | `bm25` | `low` neutral-sub | `med` neutral-sub | `med` LOOCV | `max` neutral-sub |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `file_list` (2) | 0.2876 (0.00) | 0.7364 (0.50) | 1.0000 (1.00) | 1.0000 (1.00) | 1.0000 (1.00) | 1.0000 (1.00) |
| `transcript` (2) | 0.5146 (0.00) | 0.6056 (0.50) | 0.9621 (1.00) | 0.9621 (1.00) | 0.9744 (1.00) | 0.9499 (1.00) |
| `test_log` (2) | 0.5423 (0.50) | 0.6339 (0.50) | 0.9344 (1.00) | 0.9338 (1.00) | 0.9333 (1.00) | 0.9308 (1.00) |
| `stacktrace` (2) | 0.7163 (1.00) | 0.8183 (1.00) | 0.9311 (1.00) | 0.9280 (1.00) | 0.9326 (1.00) | 0.9287 (1.00) |
| `python_code` (3) | 0.5584 (0.00) | 0.5631 (0.33) | 0.7598 (0.33) | 0.7704 (0.33) | 0.8260 (0.33) | 0.7591 (0.33) |
| `rust_code` (3) | 0.3790 (0.00) | 0.4672 (0.00) | 0.6917 (0.00) | 0.7327 (0.33) | 0.7971 (0.67) | 0.7398 (0.67) |

On structured logs, stack traces, repo file trees, and conversation transcripts, `low` neutral-sub achieves 1.00 Top-5 hit across all 8 cases and 0.9311 to 1.0000 ROC-AUC. Semantic bug localization in Python and Rust source code is harder for a 2B base model. Neutral-sub lifts `rust_code` from 0.4672 (BM25) to 0.7327 at `med`, and LOOCV head selection pushes `rust_code` to 0.7971 (0.67 Top-5 hit) and `python_code` to 0.8260.

### 5.3 Cue-mode ablation

We tested four choices of cue token positions at `low` depth (`cue_mode_ablation_low` in `bench/results_qwen35_2b_cpu.json`):

| `cue_mode` | Raw ROC-AUC | Raw Top-5 hit | Neutral-sub ROC-AUC | Neutral-sub Top-5 hit |
| --- | ---: | ---: | ---: | ---: |
| `query_only` | 0.8235 | 0.5714 | 0.8629 | 0.6429 |
| `query_and_cue` | 0.7983 | 0.5714 | 0.8579 | 0.6429 |
| `last_token` | 0.6116 | 0.2857 | 0.6892 | 0.4286 |
| `cue_only` | 0.6034 | 0.2857 | 0.6715 | 0.3571 |

Reading attention only from `last_token` or the fixed `cue_only` header loses 0.17 to 0.19 ROC-AUC relative to including the query tokens themselves. `query_only` slightly beats `query_and_cue` on both raw (`0.8235` vs `0.7983`) and neutral-sub (`0.8629` vs `0.8579`) because the fixed `"Relevant lines from the document:\n"` suffix attends heavily to generic document structure.

### 5.4 Per-head retrieval diagnostics

Across the 48 full-attention heads in `max` (6 full-attention layers x 8 query heads), retrieval quality peaks in the middle layers (layers 7, 11, and 15) and drops at the bottom (layer 3) and top (layer 23):

| Full-attention layer | Raw mean ROC-AUC | Neutral-sub mean ROC-AUC | Best head (neutral-sub AUC) | Worst head (neutral-sub AUC) |
| --- | ---: | ---: | --- | --- |
| Layer 3 | 0.6437 | 0.7217 | `L03 H7` (0.8182) | `L03 H2` (0.6225) |
| Layer 7 | 0.7819 | 0.8336 | `L07 H2` (0.8810) | `L07 H4` (0.7682) |
| Layer 11 | 0.8142 | 0.8496 | `L11 H4` (0.9113) | `L11 H5` (0.8117) |
| Layer 15 | 0.7732 | 0.8330 | `L15 H5` (0.9167) | `L15 H6` (0.7497) |
| Layer 19 | 0.7536 | 0.8433 | `L19 H0` (0.8690) | `L19 H5` (0.8208) |
| Layer 23 | 0.7017 | 0.8079 | `L23 H2` (0.8451) | `L23 H4` (0.7509) |

The top five individual heads across the entire model are `L15 H5` (0.9167), `L11 H4` (0.9113), `L07 H2` (0.8810), `L11 H3` (0.8805), and `L07 H6` (0.8780). Layer 23 heads shift toward next-token lexical prediction (`0.7017` raw mean AUC), which explains why `max` raw ROC-AUC (`0.7891`) is lower than both `low` (`0.7983`) and `med` (`0.8007`).

### 5.5 Throughput and memory scaling analysis

- **CPU prefill throughput vs context length.** At `low` depth (12 layers) on Linux CPU (`bf16`), raw prefill runs at 608.2 tok/s at 777.1 mean tokens (1,277.6 ms/case). On longer real coding-agent tool outputs (1,888 to 4,057 tokens) with `subtract_neutral=True`, measured throughput is 301.2 to 369.2 tok/s (6.27 to 10.99 s per document).
- **Prefix-cache overhead for neutral subtraction.** Reusing the prefilled `DynamicCache` keeps `subtract_neutral=True` latency overhead to 98.3 ms at `low` (7.7% over raw), 171.2 ms at `med` (7.8%), and 107.4 ms at `max` (2.4%), rather than doubling prefill time.
- **KV cache and recurrent state scaling.** Because 3 of every 4 layers are GatedDeltaNet linear-attention layers with constant-size recurrent state (`16 * 128 * 128 * 4 B = 1.00 MiB` per linear layer in `float32`, or 9.00 MiB total at `low` and 18.00 MiB at `max`), KV cache growth comes only from the full-attention layers (`2` KV heads x `256` head dim x `2` tensors x `2` bytes = `2,048 B/token/layer`).
  - At `low` (3 full-attention layers), `6,144 B/token` equals 58.59 MiB at 10K tokens, 585.94 MiB at 100K tokens, and 1,536.00 MiB at the full 262,144-token context window.
  - At `max` (6 full-attention layers), `12,288 B/token` equals 117.19 MiB at 10K tokens, 1,171.88 MiB at 100K tokens, and 3,072.00 MiB at 262,144 tokens.

### 5.6 Anonymized real coding-agent tool-output folding

We evaluated `spotlight-mini` (`low` depth, `subtract_neutral=True`, Linux CPU `bf16`, 0.475 s model load) on four queries over three anonymized tool outputs captured from real coding-agent sessions:

| Query case | Input description | Lines | Tokens read | Latency (ms) | Throughput (tok/s) | Orig. est. tokens | Budget (est. tokens) | Kept lines | Compression | Spotlight result vs BM25 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q1 | Daemon service log and git history | 137 | 4,057 | 10,988.41 | 369.2 | 3,489 | 300 | 10 | 91.4% | Top-1 hit on skipped/failed PR entries; BM25 ranked a CLI `--help` flag line first |
| Q2 | Daemon state dump and traceback (query 1) | 170 | 3,038 | 8,298.65 | 366.1 | 2,459 | 250 | 11 | 89.8% | Partial hit: ranked one banned-author log line `#1` (`1.000`), but ranked the unlabeled 5-entry dict `#6` (`0.330`) behind `skipBots` (`#2`, `0.813`); BM25 also hit the log line `#1` and missed the dict from its top 6 |
| Q3 | Daemon state dump and traceback (query 2) | 170 | 3,037 | 9,157.13 | 331.7 | 2,459 | 250 | 8 | 89.8% | Top-1 hit on the `RuntimeError` line explaining the blocked command; BM25 ranked a doc comment first |
| Q4 | GitHub JSON and Rust source excerpt | 143 | 1,888 | 6,267.22 | 301.2 | 1,693 | 300 | 22 | 82.3% | Top-1 hit on the exact `has_new_mention` timestamp comparison line; matched BM25 at rank 1 with cleaner halo |

Q2 is an instructive partial failure mode. Spotlight ranked a single banned-author log line at `#1` (`1.000`), but ranked the unlabeled 5-entry Python dictionary literal listing all five blocked authors at `#6` (`0.330`), behind an explicit `skipBots` rule (`#2`, `0.813`). That dictionary had no surrounding prose or variable name tying its keys to "banned authors", whereas another section of the same 170-line dump explicitly discussed skipping bot authors. BM25 likewise hit the single log line at `#1` and missed the unlabeled dictionary entirely from its top 6.

## 6. Verification and reproducibility

### 6.1 Test matrix

The repository includes 27 automated tests across six modules:

- `tests/test_core.py` (8 tests): depth profile geometry, `TokenLineMap` exclusion of BOS/framing/suffix tokens, multiline merged-token majority-overlap tie-breaking, sink-aware softmax denominator invariance, `max` vs `top_k_mean` pooling and neutral subtraction, normalization edge cases, fold plan ordering/halo/budget invariants, and BM25/head-tail/metric checks.
- `tests/test_torch_backend.py` (6 tests): weight key filtering and prefix stripping, config truncation, synthetic early-exit without `N x N` allocation and GQA shape check, multi-query `DynamicCache` prefix-cache equivalence against uncached runs, selective safetensors loading skipping visual/MTP/upper layers, and backend selection validation.
- `tests/test_mlx_helpers.py` (8 tests): MLX key filtering and prefix normalization, HF `conv1d` transpose and selective `+1.0` RMSNorm offset (verifying `linear_attn.norm.weight` stays unshifted), skipping conversions for `mlx-community` layouts, duck-typed array `moveaxis`, config truncation, Linux import safety, end-to-end fake-MLX forward capture and scoring (verifying `A_log` stays `float32` and `ssm_mask`/`fa_mask` dispatch), and strict rejection of unexpected or missing keys.
- `tests/test_property_fuzz.py` (1 test): deterministic stateful property fuzzer running 10,000 randomized operations across 50 seeds over `align_offsets_to_lines`, `softmax_and_mask_prefix`, `aggregate_attention_to_lines`, `normalize_scores`, `build_fold_plan`, and `bm25_score_lines`. Checks finite bounds, `[0.0, 1.0]` normalization, non-negativity, budget compliance, full contiguous partition coverage of `Keep`/`Fold` spans, and monotonicity of neutral subtraction.
- `tests/test_cli.py` (3 tests): `spot` JSON and text output, `fold` from stdin, and `bench` JSON output.
- `tests/test_server.py` (1 test): `/health`, valid `/v1/spotlight`, and HTTP 400 error handling when requesting a depth above loaded layers.

### 6.2 Reproduction commands

```bash
# Run the full 27-test suite
.venv/bin/pytest -v

# Reproduce the 14-case live benchmark (downloads Qwen/Qwen3.5-2B-Base on first run)
spotlight bench --cases bench/eval_cases.json --depths low,med,max --out bench-results.json
```

## 7. Limitations and future work

1. **Unmeasured Apple Silicon Metal performance.** `MlxQwen35Backend` is verified against upstream `ml-explore/mlx-lm` contracts through fake-MLX unit tests on Linux, but real Metal latency, throughput, and RSS on a Mac mini (`fp16`, `q8`, `q4`) remain to be measured on hardware.
2. **Small evaluation suite.** Fourteen cases are sufficient to detect large effects (such as `+0.06` to `+0.08` from neutral subtraction and layer 23 degradation), but too small to generalize LOOCV head weights across arbitrary codebases without a larger calibration corpus.
3. **Semantic code-bug ceiling.** On multi-line Python and Rust semantic bugs (`python_code`, `rust_code`), a 2B base model reaches 0.76 to 0.83 ROC-AUC with calibration, below the 0.93 to 1.00 range seen on logs, stack traces, file lists, and transcripts. Larger hybrid checkpoints or task-specific head weights may close part of this gap.
4. **Unlabeled block structures.** As Q2 showed, attention highlighting struggles when the answer is a bare data literal with no inline key, heading, or comment explaining what the block represents. Adding lightweight structural cues (such as retaining block headers when folding) is a direct next step.

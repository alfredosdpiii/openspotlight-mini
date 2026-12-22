from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

import numpy as np

from spotlight_mini.prompt import NEUTRAL_QUERY, encode_document_prefix, encode_query_suffix
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    per_head_line_scores,
    softmax_and_mask_prefix,
)
from spotlight_mini.types import (
    DEFAULT_MODEL_ID,
    Depth,
    DepthProfile,
    LinePooling,
    ModelArchitecture,
    ModelLoadStats,
    ModelSpec,
    SpotlightResponse,
    parse_model_spec,
    resolve_model_preset,
    select_required_safetensors_files,
)

_SHARD_ALLOW_BASE_PATTERNS = (
    "config.json",
    "tokenizer*",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "generation_config.json",
    "model.safetensors.index.json",
)


def _is_missing_hf_entry_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    try:
        from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

        if isinstance(exc, (EntryNotFoundError, LocalEntryNotFoundError)):
            return True
        if isinstance(exc, HfHubHTTPError) and getattr(exc.response, "status_code", None) == 404:
            return True
    except Exception:
        pass
    return False

_TEXT_PREFIXES = (
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
)
_SKIP_PREFIXES = (
    "vision_tower.",
    "model.visual.",
    "visual.",
    "mtp.",
    "lm_head",
    "language_model.lm_head",
)
_OFFSET_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)
_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.")


def clean_mlx_weight_key(key: str) -> str:
    """Strip HF or mlx-community wrapper prefixes to match Qwen3_5TextModel parameter names."""
    for prefix in _TEXT_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def should_keep_mlx_weight_key(key: str, stop_layer: int) -> bool:
    """Return True only for text embeddings and decoder layers strictly below stop_layer."""
    if key.startswith(_SKIP_PREFIXES) or ".visual." in key or "vision_tower" in key:
        return False
    clean = clean_mlx_weight_key(key)
    if clean == "embed_tokens.weight":
        return True
    match = _LAYER_KEY_RE.match(clean)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    return 0 <= layer_idx < stop_layer


def filter_mlx_weight_keys(keys: Iterable[str], stop_layer: int) -> tuple[list[str], list[str]]:
    """Partition checkpoint tensor keys into kept and skipped lists for truncated loading."""
    kept: list[str] = []
    skipped: list[str] = []
    for key in keys:
        if should_keep_mlx_weight_key(key, stop_layer):
            kept.append(key)
        else:
            skipped.append(key)
    return kept, skipped


def _is_offset_norm_key(clean_key: str) -> bool:
    return clean_key == "norm.weight" or clean_key.endswith(_OFFSET_NORM_SUFFIXES)


def _moveaxis_2_1(tensor: Any) -> Any:
    if hasattr(tensor, "moveaxis"):
        return tensor.moveaxis(2, 1)
    return np.moveaxis(tensor, 2, 1)


def sanitize_mlx_weights(weights: Mapping[str, Any], stop_layer: int) -> dict[str, Any]:
    """Filter, prefix-normalize, and apply HF->MLX conv1d/RMSNorm conversions."""
    from_hugging_face = any(
        key.endswith("conv1d.weight") and tensor.shape[-1] != 1
        for key, tensor in weights.items()
    )
    sanitized: dict[str, Any] = {}
    for key, tensor in weights.items():
        if not should_keep_mlx_weight_key(key, stop_layer):
            continue
        clean_key = clean_mlx_weight_key(key)
        if clean_key.endswith("conv1d.weight") and tensor.shape[-1] != 1:
            tensor = _moveaxis_2_1(tensor)
        if from_hugging_face and _is_offset_norm_key(clean_key):
            tensor = tensor + 1.0
        sanitized[clean_key] = tensor
    return sanitized


def _flatten_param_keys(tree: Any, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    if isinstance(tree, dict):
        for name, value in tree.items():
            sub = f"{prefix}.{name}" if prefix else str(name)
            keys.update(_flatten_param_keys(value, sub))
    elif isinstance(tree, (list, tuple)):
        for idx, value in enumerate(tree):
            sub = f"{prefix}.{idx}" if prefix else str(idx)
            keys.update(_flatten_param_keys(value, sub))
    elif prefix:
        keys.add(prefix)
    return keys


def truncate_mlx_text_config(
    raw_config: Mapping[str, Any],
    stop_layer: int,
    context_length: int | None = None,
) -> dict[str, Any]:
    spec = parse_model_spec(
        raw_config,
        model_id=str(raw_config.get("_name_or_path", "config")),
        context_length=context_length,
    )
    nested = raw_config.get("text_config")
    text_cfg = dict(nested) if isinstance(nested, Mapping) else dict(raw_config)
    text_cfg["num_hidden_layers"] = stop_layer
    if "layer_types" in text_cfg and isinstance(text_cfg["layer_types"], list):
        text_cfg["layer_types"] = list(text_cfg["layer_types"][:stop_layer])
    text_cfg.pop("vision_config", None)

    if spec.context.rope_type == "yarn":
        orig_max_pos = spec.context.native_context_length
        target_ctx = spec.context.effective_context_length
        factor = float(target_ctx) / float(orig_max_pos)
        text_cfg["max_position_embeddings"] = target_ctx
        if spec.architecture in (
            ModelArchitecture.QWEN3_5_TEXT,
            ModelArchitecture.QWEN4_MOE_TEXT,
            ModelArchitecture.QWEN4_TEXT,
        ):
            rope_params = dict(text_cfg.get("rope_parameters") or {})
            rope_params["rope_type"] = "yarn"
            rope_params["factor"] = factor
            rope_params["original_max_position_embeddings"] = orig_max_pos
            text_cfg["rope_parameters"] = rope_params
        else:
            rope_scaling = dict(text_cfg.get("rope_scaling") or {})
            rope_scaling["rope_type"] = "yarn"
            rope_scaling["factor"] = factor
            rope_scaling["original_max_position_embeddings"] = orig_max_pos
            text_cfg["rope_scaling"] = rope_scaling

    return text_cfg


class MlxQwen35Backend:
    backend_name = "mlx"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_depth: Depth = Depth.MAX,
        quantization: Literal["fp16", "q8", "q4"] = "fp16",
        cue_mode: str = "query_and_cue",
        local_files_only: bool = False,
        context_length: int | None = None,
        prefill_chunk_size: int = 4096,
    ) -> None:
        if prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            import mlx.nn as nn  # type: ignore[import-not-found]
            from mlx_lm.layers.attention import create_attention_mask  # type: ignore[import-not-found]
            from mlx_lm.layers.recurrent import create_ssm_mask  # type: ignore[import-not-found]
            from mlx_lm.models.cache import ArraysCache, KVCache  # type: ignore[import-not-found]
            from mlx_lm.models.qwen3_5.config import TextModelArgs  # type: ignore[import-not-found]
            from mlx_lm.models.qwen3_5.model import Qwen3_5TextModel  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "MlxQwen35Backend requires Apple Silicon macOS with mlx and mlx-lm installed "
                "(`uv sync --extra mlx`)."
            ) from exc

        from transformers import AutoTokenizer

        resolved_model_id, resolved_ctx = resolve_model_preset(model_id, context_length)
        self._mx = mx
        self._nn = nn
        self._create_attention_mask = create_attention_mask
        self._create_ssm_mask = create_ssm_mask
        self._ArraysCache = ArraysCache
        self._KVCache = KVCache
        self.model_id = resolved_model_id
        self.max_depth = max_depth
        self.quantization = quantization
        self.cue_mode = cue_mode
        self.prefill_chunk_size = prefill_chunk_size
        self.device = "metal"

        model_path = Path(resolved_model_id)
        if model_path.is_dir():
            snap_dir = model_path
            raw_cfg = json.loads((snap_dir / "config.json").read_text())
            self._bind_model_spec(
                parse_model_spec(raw_cfg, resolved_model_id, context_length=resolved_ctx),
                max_depth,
            )
            index_path = snap_dir / "model.safetensors.index.json"
            if index_path.is_file():
                index_data = json.loads(index_path.read_text())
                required_shards, total_shards = select_required_safetensors_files(
                    index_data,
                    self.loaded_layers,
                    should_keep_mlx_weight_key,
                )
                sf_files = [snap_dir / shard for shard in required_shards]
                loaded_shards = len(sf_files)
            else:
                sf_files = sorted(snap_dir.glob("*.safetensors"))
                loaded_shards = len(sf_files)
                total_shards = len(sf_files)
        else:
            from huggingface_hub import hf_hub_download, snapshot_download

            cfg_path = Path(
                hf_hub_download(resolved_model_id, "config.json", local_files_only=local_files_only)
            )
            raw_cfg = json.loads(cfg_path.read_text())
            self._bind_model_spec(
                parse_model_spec(raw_cfg, resolved_model_id, context_length=resolved_ctx),
                max_depth,
            )

            index_data = None
            try:
                idx_path = Path(
                    hf_hub_download(
                        resolved_model_id,
                        "model.safetensors.index.json",
                        local_files_only=local_files_only,
                    )
                )
                index_data = json.loads(idx_path.read_text())
            except Exception as exc:
                if not _is_missing_hf_entry_error(exc):
                    raise

            if index_data is not None:
                required_shards, total_shards = select_required_safetensors_files(
                    index_data,
                    self.loaded_layers,
                    should_keep_mlx_weight_key,
                )
                snap_dir = Path(
                    snapshot_download(
                        resolved_model_id,
                        allow_patterns=[*_SHARD_ALLOW_BASE_PATTERNS, *required_shards],
                        local_files_only=local_files_only,
                    )
                )
                sf_files = [snap_dir / shard for shard in required_shards]
                loaded_shards = len(sf_files)
            else:
                snap_dir = Path(
                    snapshot_download(
                        resolved_model_id,
                        ignore_patterns=[
                            "*.md",
                            "preprocessor_config.json",
                            "video_preprocessor_config.json",
                        ],
                        local_files_only=local_files_only,
                    )
                )
                sf_files = sorted(snap_dir.glob("*.safetensors"))
                loaded_shards = len(sf_files)
                total_shards = len(sf_files)

        text_cfg = truncate_mlx_text_config(raw_cfg, self.loaded_layers, context_length=resolved_ctx)
        self.tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))

        model_args = TextModelArgs.from_dict(text_cfg)
        self.model = Qwen3_5TextModel(model_args)

        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files found in {snap_dir}")

        raw_kept: dict[str, Any] = {}
        skipped_visual = skipped_mtp = skipped_upper = skipped_other = 0

        for sf_path in sf_files:
            all_weights = mx.load(str(sf_path))
            for key, tensor in all_weights.items():
                if not should_keep_mlx_weight_key(key, self.loaded_layers):
                    if key.startswith(("vision_tower.", "model.visual.", "visual.")) or ".visual." in key or "vision_tower" in key:
                        skipped_visual += 1
                    elif key.startswith("mtp."):
                        skipped_mtp += 1
                    elif _LAYER_KEY_RE.match(clean_mlx_weight_key(key)):
                        skipped_upper += 1
                    else:
                        skipped_other += 1
                    continue
                raw_kept[key] = tensor

        sanitized = sanitize_mlx_weights(raw_kept, self.loaded_layers)
        loaded_weights: dict[str, Any] = {}
        loaded_params = 0
        for clean_key, tensor in sanitized.items():
            cast_tensor = tensor.astype(mx.float16) if (quantization == "fp16" and not clean_key.endswith("A_log")) else tensor
            loaded_weights[clean_key] = cast_tensor
            loaded_params += int(tensor.size)

        expected_keys = _flatten_param_keys(self.model.parameters())
        if expected_keys:
            unexpected = sorted(set(loaded_weights) - expected_keys)
            if unexpected:
                raise RuntimeError(f"Unexpected keys while loading truncated Qwen3_5TextModel: {unexpected[:5]}")
            bad_missing = sorted(k for k in expected_keys - set(loaded_weights) if k != "norm.weight")
            if bad_missing:
                raise RuntimeError(f"Missing required keys in truncated Qwen3_5TextModel: {bad_missing[:5]}")

        self.model.load_weights(list(loaded_weights.items()), strict=False)
        if quantization in ("q8", "q4"):
            bits = 8 if quantization == "q8" else 4
            nn.quantize(self.model, group_size=64, bits=bits)
        mx.eval(self.model.parameters())

        self.load_stats = ModelLoadStats(
            loaded_layers=self.loaded_layers,
            loaded_tensors=len(loaded_weights),
            loaded_params=loaded_params,
            skipped_tensors=skipped_visual + skipped_mtp + skipped_upper + skipped_other,
            skipped_visual=skipped_visual,
            skipped_mtp=skipped_mtp,
            skipped_upper_layers=skipped_upper,
            skipped_other=skipped_other,
            loaded_shards=loaded_shards,
            total_shards=total_shards,
        )

    def _bind_model_spec(self, spec: ModelSpec, max_depth: Depth) -> None:
        if spec.architecture != ModelArchitecture.QWEN3_5_TEXT:
            raise ValueError(
                f"MlxQwen35Backend currently supports only '{ModelArchitecture.QWEN3_5_TEXT.value}'; "
                f"got '{spec.architecture.value}' for '{spec.model_id}'. Use --backend torch."
            )
        self.model_spec = spec
        self.architecture = spec.architecture
        self.depth_profiles = spec.depth_profiles
        self.context_length = spec.context.effective_context_length
        self.loaded_layers = spec.depth_profiles[max_depth].stop_layer

    def profile_for_depth(
        self,
        depth: Depth | str,
        head_weights: dict[int, tuple[float, ...]] | None = None,
    ) -> DepthProfile:
        parsed = depth if isinstance(depth, Depth) else Depth(depth)
        base = self.depth_profiles[parsed]
        if head_weights is None:
            return base
        return DepthProfile(
            depth=base.depth,
            stop_layer=base.stop_layer,
            read_layers=base.read_layers,
            head_weights=head_weights,
        )

    def _extract_qk(self, layer: Any, h: Any, offset: int = 0) -> tuple[Any, Any]:
        mx = self._mx
        normed = layer.input_layernorm(h)
        attn = layer.self_attn
        batch, seq_len, _ = normed.shape
        q_proj_out = attn.q_proj(normed)
        q_and_gate = q_proj_out.reshape(batch, seq_len, attn.num_attention_heads, -1)
        q_raw, _gate = mx.split(q_and_gate, 2, axis=-1)
        q = attn.q_norm(q_raw).transpose(0, 2, 1, 3)
        k = attn.k_norm(
            attn.k_proj(normed).reshape(batch, seq_len, attn.num_key_value_heads, attn.head_dim)
        ).transpose(0, 2, 1, 3)
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)
        return q, k

    def _extract_k_only(self, layer: Any, h: Any, offset: int = 0) -> Any:
        normed = layer.input_layernorm(h)
        attn = layer.self_attn
        batch, seq_len, _ = normed.shape
        k = attn.k_norm(
            attn.k_proj(normed).reshape(batch, seq_len, attn.num_key_value_heads, attn.head_dim)
        ).transpose(0, 2, 1, 3)
        return attn.rope(k, offset=offset)

    def _cue_logits(
        self,
        q: Any,
        k: Any,
        cue_rel_positions: list[int],
        cue_abs_positions: list[int],
        attn: Any,
    ) -> np.ndarray:
        mx = self._mx
        n_rep = attn.num_attention_heads // attn.num_key_value_heads
        k_rep = mx.repeat(k, n_rep, axis=1) if n_rep > 1 else k

        cue_rel_idx = mx.array(cue_rel_positions, dtype=mx.int32)
        q_cue = q[:, :, cue_rel_idx, :].astype(mx.float32)
        k_f = k_rep.astype(mx.float32)
        logits = mx.matmul(q_cue, k_f.transpose(0, 1, 3, 2)) * attn.scale

        total_len = int(k_f.shape[2])
        pos_col = mx.array(cue_abs_positions, dtype=mx.int32)[:, None]
        k_row = mx.arange(total_len)[None, :]
        causal_mask = k_row > pos_col
        logits = mx.where(causal_mask[None, None, :, :], -mx.inf, logits)
        mx.eval(logits)
        return np.array(logits[0], dtype=np.float32)

    def _clone_cache_entry(self, entry: Any) -> Any:
        mx = self._mx
        if hasattr(entry, "keys") and hasattr(entry, "values") and hasattr(entry, "offset"):
            cloned = self._KVCache()
            if entry.keys is not None and entry.values is not None and entry.offset > 0:
                cloned.keys = mx.array(entry.keys[..., : entry.offset, :])
                cloned.values = mx.array(entry.values[..., : entry.offset, :])
                cloned.offset = entry.offset
            return cloned
        cloned = self._ArraysCache(size=len(entry.cache))
        cloned.cache = [mx.array(arr) if arr is not None else None for arr in entry.cache]
        if hasattr(entry, "left_padding"):
            cloned.left_padding = entry.left_padding
        if hasattr(entry, "lengths"):
            cloned.lengths = entry.lengths
        return cloned

    def _clone_cache(self, prefix_cache: list[Any]) -> list[Any]:
        return [self._clone_cache_entry(entry) for entry in prefix_cache]

    @staticmethod
    def _cache_entry_arrays(entry: Any) -> list[Any]:
        if hasattr(entry, "keys") and hasattr(entry, "values"):
            return [arr for arr in (entry.keys, entry.values) if arr is not None]
        if hasattr(entry, "cache"):
            return [arr for arr in entry.cache if arr is not None]
        return []

    def _eval_cache_and_extras(self, cache: list[Any], *extras: Any) -> None:
        arrays: list[Any] = []
        for entry in cache:
            arrays.extend(self._cache_entry_arrays(entry))
        arrays.extend(extra for extra in extras if extra is not None)
        if arrays:
            self._mx.eval(*arrays)

    def _run_layers_and_capture(
        self,
        input_ids: list[int],
        cue_positions: list[int],
        profile: DepthProfile,
    ) -> dict[int, np.ndarray]:
        mx = self._mx
        tokens = mx.array([input_ids], dtype=mx.int32)
        h = self.model.embed_tokens(tokens)
        fa_mask = self._create_attention_mask(h, None)
        ssm_mask = self._create_ssm_mask(h, None)
        read_set = set(profile.read_layers)
        captured: dict[int, np.ndarray] = {}

        for layer_idx in range(profile.stop_layer):
            layer = self.model.layers[layer_idx]
            if layer_idx in read_set:
                q, k = self._extract_qk(layer, h, offset=0)
                captured[layer_idx] = self._cue_logits(q, k, cue_positions, cue_positions, layer.self_attn)
                if layer_idx == profile.stop_layer - 1:
                    break

            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)

        return captured

    def _cache_mask_handles(self, cache: list[Any], last_idx: int) -> tuple[Any, Any]:
        fa_cache = next((cache[i] for i in range(last_idx) if not self.model.layers[i].is_linear), None)
        ssm_cache = next((cache[i] for i in range(last_idx) if self.model.layers[i].is_linear), None)
        return fa_cache, ssm_cache

    def _prefill_chunk(
        self,
        chunk_ids: list[int],
        start: int,
        last_idx: int,
        capture_last: bool,
        cache: list[Any],
        fa_cache: Any,
        ssm_cache: Any,
    ) -> Any | None:
        h = self.model.embed_tokens(self._mx.array([chunk_ids], dtype=self._mx.int32))
        fa_mask = self._create_attention_mask(h, fa_cache)
        ssm_mask = self._create_ssm_mask(h, ssm_cache)
        for layer_idx in range(last_idx):
            layer = self.model.layers[layer_idx]
            h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=cache[layer_idx])
        last_k = self._extract_k_only(self.model.layers[last_idx], h, offset=start) if capture_last else None
        self._eval_cache_and_extras(cache[:last_idx], last_k)
        return last_k

    def _prefill_prefix(
        self,
        prefix_ids: list[int],
        profile: DepthProfile,
    ) -> tuple[list[Any], dict[int, Any]]:
        if self.prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {self.prefill_chunk_size}")
        cache = [
            self._ArraysCache(size=2) if layer.is_linear else self._KVCache()
            for layer in self.model.layers[: profile.stop_layer]
        ]
        last_idx = profile.stop_layer - 1
        capture_last = last_idx in set(profile.read_layers)
        fa_cache, ssm_cache = self._cache_mask_handles(cache, last_idx)
        last_k_chunks: list[Any] = []

        for start in range(0, len(prefix_ids), self.prefill_chunk_size):
            chunk_ids = prefix_ids[start : start + self.prefill_chunk_size]
            chunk_k = self._prefill_chunk(chunk_ids, start, last_idx, capture_last, cache, fa_cache, ssm_cache)
            if chunk_k is not None:
                last_k_chunks.append(chunk_k)

        prefix_last_k: dict[int, Any] = {}
        if last_k_chunks:
            prefix_last_k[last_idx] = (
                last_k_chunks[0] if len(last_k_chunks) == 1 else self._mx.concatenate(last_k_chunks, axis=2)
            )
            self._mx.eval(prefix_last_k[last_idx])
        return cache, prefix_last_k

    @staticmethod
    def _prefix_keys_for_layer(layer_idx: int, prefix_last_k: dict[int, Any], suffix_cache: list[Any]) -> Any:
        if layer_idx in prefix_last_k:
            return prefix_last_k[layer_idx]
        entry = suffix_cache[layer_idx]
        if entry.keys is None or entry.offset <= 0:
            raise RuntimeError(f"Missing cached keys for layer {layer_idx}")
        return entry.keys[..., : entry.offset, :]

    def _capture_suffix_layer(
        self,
        layer_idx: int,
        layer: Any,
        h: Any,
        prefix_len: int,
        prefix_last_k: dict[int, Any],
        suffix_cache: list[Any],
        cue_rel_positions: list[int],
        cue_abs_positions: list[int],
    ) -> np.ndarray:
        q_suf, k_suf = self._extract_qk(layer, h, offset=prefix_len)
        k_pref = self._prefix_keys_for_layer(layer_idx, prefix_last_k, suffix_cache)
        k_full = self._mx.concatenate([k_pref, k_suf], axis=2)
        return self._cue_logits(q_suf, k_full, cue_rel_positions, cue_abs_positions, layer.self_attn)

    def _run_suffix_with_cache(
        self,
        suffix_ids: list[int],
        cue_rel_positions: list[int],
        prefix_len: int,
        prefix_cache: list[Any],
        prefix_last_k: dict[int, Any],
        profile: DepthProfile,
        copy_cache: bool = True,
    ) -> dict[int, np.ndarray]:
        suffix_cache = self._clone_cache(prefix_cache) if copy_cache else prefix_cache
        h = self.model.embed_tokens(self._mx.array([suffix_ids], dtype=self._mx.int32))
        last_idx = profile.stop_layer - 1
        fa_cache, ssm_cache = self._cache_mask_handles(suffix_cache, last_idx)
        fa_mask = self._create_attention_mask(h, fa_cache)
        ssm_mask = self._create_ssm_mask(h, ssm_cache)
        read_set = set(profile.read_layers)
        cue_abs_positions = [prefix_len + idx for idx in cue_rel_positions]
        captured: dict[int, np.ndarray] = {}

        for layer_idx in range(profile.stop_layer):
            layer = self.model.layers[layer_idx]
            if layer_idx in read_set:
                captured[layer_idx] = self._capture_suffix_layer(
                    layer_idx, layer, h, prefix_len, prefix_last_k, suffix_cache, cue_rel_positions, cue_abs_positions
                )
                if layer_idx == last_idx:
                    break
            h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=suffix_cache[layer_idx])

        return captured

    def score_prompt(
        self,
        lines: list[str],
        queries: list[str],
        profile: DepthProfile,
        pooling: LinePooling = LinePooling.TOP_K_MEAN,
        top_k: int = 3,
        subtract_neutral: bool = False,
    ) -> SpotlightResponse:
        resp, _ = self.score_prompt_detailed(
            lines=lines,
            queries=queries,
            profile=profile,
            pooling=pooling,
            top_k=top_k,
            subtract_neutral=subtract_neutral,
            include_per_head=False,
        )
        return resp

    def score_prompt_detailed(
        self,
        lines: list[str],
        queries: list[str],
        profile: DepthProfile,
        pooling: LinePooling = LinePooling.TOP_K_MEAN,
        top_k: int = 3,
        subtract_neutral: bool = False,
        include_per_head: bool = True,
        cue_mode: str | None = None,
        use_prefix_cache: bool = True,
    ) -> tuple[SpotlightResponse, list[np.ndarray] | None]:
        if profile.stop_layer > self.loaded_layers:
            raise ValueError(
                f"Requested depth {profile.depth.value} requires {profile.stop_layer} layers, "
                f"but only {self.loaded_layers} are loaded."
            )

        t0 = time.perf_counter()
        active_cue_mode = cue_mode or self.cue_mode
        prefix_ids, token_map = encode_document_prefix(self.tokenizer, lines)
        prefix_len = len(prefix_ids)

        encoded_neutral = (
            encode_query_suffix(self.tokenizer, NEUTRAL_QUERY, cue_mode=active_cue_mode)
            if subtract_neutral
            else None
        )
        encoded_queries = [
            encode_query_suffix(self.tokenizer, query, cue_mode=active_cue_mode)
            for query in queries
        ]

        suffix_lens = [len(s) for s, _ in encoded_queries]
        if encoded_neutral is not None:
            suffix_lens.append(len(encoded_neutral[0]))
        max_suffix_len = max(suffix_lens, default=0)
        total_needed = prefix_len + max_suffix_len
        if total_needed > self.context_length:
            raise ValueError(
                f"Prompt requires {total_needed} tokens (prefix={prefix_len}, suffix={max_suffix_len}), "
                f"exceeding effective context_length={self.context_length} for {self.model_id}. "
                f"Pass --context-length 1048576 (or context_length=1048576) to enable YaRN scaling."
            )

        total_suffix_runs = len(encoded_queries) + (1 if encoded_neutral is not None else 0)
        can_use_prefix_cache = use_prefix_cache and prefix_len > 0 and (
            total_suffix_runs > 1 or prefix_len > self.prefill_chunk_size
        )
        prefix_cache: list[Any] | None = None
        prefix_last_k: dict[int, Any] = {}
        if can_use_prefix_cache:
            prefix_cache, prefix_last_k = self._prefill_prefix(prefix_ids, profile)
        copy_cache = total_suffix_runs > 1

        def run_encoded_suffix(suffix_ids: list[int], cue_rel: list[int]) -> np.ndarray:
            layer_logits = (
                self._run_suffix_with_cache(
                    suffix_ids, cue_rel, prefix_len, prefix_cache, prefix_last_k, profile, copy_cache=copy_cache
                )
                if (can_use_prefix_cache and prefix_cache is not None)
                else self._run_layers_and_capture(
                    prefix_ids + suffix_ids, [prefix_len + idx for idx in cue_rel], profile
                )
            )
            return np.stack(
                [softmax_and_mask_prefix(layer_logits[l], token_map)[..., :prefix_len] for l in profile.read_layers],
                axis=0,
            )

        neutral_probs: np.ndarray | None = None
        if encoded_neutral is not None:
            neutral_probs = run_encoded_suffix(*encoded_neutral)

        head_weight_arr = None
        if profile.head_weights is not None:
            head_weight_arr = np.array([profile.head_weights[l] for l in profile.read_layers], dtype=np.float64)

        all_scores: list[list[float]] = []
        per_head_list: list[np.ndarray] | None = [] if include_per_head else None
        total_tokens = prefix_len
        for suffix_ids, cue_rel in encoded_queries:
            total_tokens += len(suffix_ids)
            probs = run_encoded_suffix(suffix_ids, cue_rel)
            scores = aggregate_attention_to_lines(
                probs,
                token_map,
                pooling=pooling,
                top_k=top_k,
                head_weights=head_weight_arr,
                neutral_attn=neutral_probs,
            )
            all_scores.append(scores)
            if per_head_list is not None:
                per_head_list.append(
                    per_head_line_scores(
                        probs,
                        token_map,
                        pooling=pooling,
                        top_k=top_k,
                        neutral_attn=neutral_probs,
                    )
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp = SpotlightResponse(
            scores=all_scores,
            tokens_read=total_tokens,
            layers_run=profile.stop_layer,
            read_layers=list(profile.read_layers),
            latency_ms=round(latency_ms, 2),
            backend=self.backend_name,
            model=self.model_id,
        )
        return resp, per_head_list

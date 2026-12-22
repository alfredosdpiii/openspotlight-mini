from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_compression_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Model,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb as apply_qwen2_rotary_pos_emb,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb as apply_qwen3_rotary_pos_emb,
)
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb as apply_qwen35_rotary_pos_emb,
    repeat_kv,
)
from transformers.models.qwen4.configuration_qwen4 import Qwen4TextConfig
from transformers.models.qwen4.modeling_qwen4 import (
    Qwen4TextModel,
    Qwen4TextRotaryEmbedding,
    apply_rotary_pos_emb as apply_qwen4_rotary_pos_emb,
)
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextModel,
    Qwen4MoeTextRotaryEmbedding,
    apply_rotary_pos_emb as apply_qwen4_moe_rotary_pos_emb,
)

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
    TokenLineMap,
    parse_model_spec,
    resolve_model_preset,
    select_required_safetensors_files,
)

_LAYER_KEY_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.")
_NGRAM_SHARD_KEY_RE = re.compile(r"^(.*ngram_embedding)\.shard_(\d+)\.weight$")

_SHARD_ALLOW_BASE_PATTERNS = (
    "config.json",
    "tokenizer*",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "generation_config.json",
    "model.safetensors.index.json",
)


@dataclass(frozen=True)
class _TorchFamilyAdapter:
    architecture: ModelArchitecture
    config_cls: type[Any]
    model_cls: type[Any]
    rotary_cls: type[Any]
    apply_rope: Callable[..., Any]
    has_gated_q: bool
    has_qk_norm: bool
    uses_mrope: bool
    has_linear_attention: bool
    rope_config_key: str
    uses_hyper_connections: bool = False
    optional_missing_key_prefixes: tuple[str, ...] = ("norm.weight",)


_FAMILY_ADAPTERS: dict[ModelArchitecture, _TorchFamilyAdapter] = {
    ModelArchitecture.QWEN3_5_TEXT: _TorchFamilyAdapter(
        architecture=ModelArchitecture.QWEN3_5_TEXT,
        config_cls=Qwen3_5TextConfig,
        model_cls=Qwen3_5TextModel,
        rotary_cls=Qwen3_5TextRotaryEmbedding,
        apply_rope=apply_qwen35_rotary_pos_emb,
        has_gated_q=True,
        has_qk_norm=True,
        uses_mrope=True,
        has_linear_attention=True,
        rope_config_key="rope_parameters",
    ),
    ModelArchitecture.QWEN4_MOE_TEXT: _TorchFamilyAdapter(
        architecture=ModelArchitecture.QWEN4_MOE_TEXT,
        config_cls=Qwen4MoeTextConfig,
        model_cls=Qwen4MoeTextModel,
        rotary_cls=Qwen4MoeTextRotaryEmbedding,
        apply_rope=apply_qwen4_moe_rotary_pos_emb,
        has_gated_q=True,
        has_qk_norm=True,
        uses_mrope=True,
        has_linear_attention=True,
        rope_config_key="rope_parameters",
        uses_hyper_connections=True,
        optional_missing_key_prefixes=("hyper_connection_mixer.",),
    ),
    ModelArchitecture.QWEN4_TEXT: _TorchFamilyAdapter(
        architecture=ModelArchitecture.QWEN4_TEXT,
        config_cls=Qwen4TextConfig,
        model_cls=Qwen4TextModel,
        rotary_cls=Qwen4TextRotaryEmbedding,
        apply_rope=apply_qwen4_rotary_pos_emb,
        has_gated_q=True,
        has_qk_norm=True,
        uses_mrope=True,
        has_linear_attention=True,
        rope_config_key="rope_parameters",
        uses_hyper_connections=True,
        optional_missing_key_prefixes=("hyper_connection_mixer.",),
    ),
    ModelArchitecture.QWEN2: _TorchFamilyAdapter(
        architecture=ModelArchitecture.QWEN2,
        config_cls=Qwen2Config,
        model_cls=Qwen2Model,
        rotary_cls=Qwen2RotaryEmbedding,
        apply_rope=apply_qwen2_rotary_pos_emb,
        has_gated_q=False,
        has_qk_norm=False,
        uses_mrope=False,
        has_linear_attention=False,
        rope_config_key="rope_scaling",
    ),
    ModelArchitecture.QWEN3: _TorchFamilyAdapter(
        architecture=ModelArchitecture.QWEN3,
        config_cls=Qwen3Config,
        model_cls=Qwen3Model,
        rotary_cls=Qwen3RotaryEmbedding,
        apply_rope=apply_qwen3_rotary_pos_emb,
        has_gated_q=False,
        has_qk_norm=True,
        uses_mrope=False,
        has_linear_attention=False,
        rope_config_key="rope_scaling",
    ),
}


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


def should_keep_torch_weight_key(key: str, stop_layer: int) -> bool:
    """Return True only for text embeddings and decoder layers strictly below stop_layer."""
    if key.startswith(("model.visual.", "visual.", "mtp.", "lm_head")):
        return False
    if key.endswith("embed_tokens.weight") and "visual" not in key:
        return True
    match = _LAYER_KEY_RE.match(key)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    return 0 <= layer_idx < stop_layer


def filter_torch_weight_keys(keys: Iterable[str], stop_layer: int) -> tuple[list[str], list[str]]:
    """Partition checkpoint tensor keys into kept and skipped lists for truncated loading."""
    kept: list[str] = []
    skipped: list[str] = []
    for key in keys:
        if should_keep_torch_weight_key(key, stop_layer):
            kept.append(key)
        else:
            skipped.append(key)
    return kept, skipped


def strip_text_model_prefix(key: str) -> str:
    """Map checkpoint keys onto bare *TextModel / *Model parameter names."""
    for prefix in ("model.language_model.", "language_model.", "model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def truncate_torch_text_config(
    raw_config: Mapping[str, Any],
    stop_layer: int,
    context_length: int | None = None,
) -> Any:
    """Extract and truncate a supported text config to stop_layer with optional YaRN scaling."""
    spec = parse_model_spec(
        raw_config,
        model_id=str(raw_config.get("_name_or_path", "config")),
        context_length=context_length,
    )
    adapter = _FAMILY_ADAPTERS[spec.architecture]
    nested = raw_config.get("text_config")
    text_cfg = dict(nested) if isinstance(nested, Mapping) else dict(raw_config)
    text_cfg["num_hidden_layers"] = stop_layer
    if "layer_types" in text_cfg and isinstance(text_cfg["layer_types"], list):
        text_cfg["layer_types"] = list(text_cfg["layer_types"][:stop_layer])
    if "max_window_layers" in text_cfg and text_cfg["max_window_layers"] is not None:
        text_cfg["max_window_layers"] = min(int(text_cfg["max_window_layers"]), stop_layer)
    ple_ids = text_cfg.get("ple_layer_ids")
    if isinstance(ple_ids, Sequence) and not isinstance(ple_ids, (str, bytes)):
        text_cfg["ple_layer_ids"] = [int(lid) for lid in ple_ids if int(lid) <= stop_layer]
    text_cfg.pop("vision_config", None)
    text_cfg.pop("dtype", None)

    if spec.context.rope_type == "yarn":
        _apply_yarn_config(text_cfg, adapter, spec)

    config = adapter.config_cls(**text_cfg)
    config._attn_implementation = "sdpa"
    return config


def _apply_yarn_config(text_cfg: dict[str, Any], adapter: _TorchFamilyAdapter, spec: ModelSpec) -> None:
    orig_max_pos = spec.context.native_context_length
    target_ctx = spec.context.effective_context_length
    factor = float(target_ctx) / float(orig_max_pos)
    text_cfg["max_position_embeddings"] = target_ctx

    if adapter.rope_config_key == "rope_parameters":
        rope_params = dict(text_cfg.get("rope_parameters") or {})
        rope_params["rope_type"] = "yarn"
        rope_params["factor"] = factor
        rope_params["original_max_position_embeddings"] = orig_max_pos
        text_cfg["rope_parameters"] = rope_params
        return

    # transformers 5.x serializes rope_parameters; pop it while preserving rope_theta so
    # rope_scaling applies cleanly without duplicate-key mismatch warnings.
    existing_rp = text_cfg.pop("rope_parameters", None)
    if isinstance(existing_rp, Mapping) and "rope_theta" not in text_cfg and "rope_theta" in existing_rp:
        text_cfg["rope_theta"] = existing_rp["rope_theta"]
    rope_scaling = dict(text_cfg.get("rope_scaling") or {})
    rope_scaling["rope_type"] = "yarn"
    rope_scaling["factor"] = factor
    rope_scaling["original_max_position_embeddings"] = orig_max_pos
    text_cfg["rope_scaling"] = rope_scaling


def _default_device_and_dtype(device: str | None, dtype: torch.dtype | None) -> tuple[torch.device, torch.dtype]:
    if device is None or device == "auto":
        if torch.cuda.is_available():
            resolved_device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved_device = torch.device("mps")
        else:
            resolved_device = torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    if dtype is not None:
        resolved_dtype = dtype
    elif resolved_device.type == "cuda":
        resolved_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif resolved_device.type == "mps":
        resolved_dtype = torch.float16
    else:
        resolved_dtype = torch.bfloat16
    return resolved_device, resolved_dtype


def _build_position_ids(
    adapter: _TorchFamilyAdapter,
    batch_size: int,
    seq_len: int,
    past_seen_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = torch.arange(past_seen_tokens, past_seen_tokens + seq_len, device=device, dtype=torch.long)
    text_pos = base.unsqueeze(0).expand(batch_size, -1)
    if adapter.uses_mrope:
        rope_pos = base.view(1, 1, -1).expand(3, batch_size, -1)
    else:
        rope_pos = text_pos
    return text_pos, rope_pos


def _build_causal_mask_mapping(
    adapter: _TorchFamilyAdapter,
    model: Any,
    embed_states: torch.Tensor,
    text_pos: torch.Tensor,
    cache: DynamicCache | None,
) -> dict[str, torch.Tensor | None]:
    if adapter.uses_hyper_connections:
        q4_mask_kwargs = {
            "config": model.config,
            "inputs_embeds": embed_states,
            "attention_mask": None,
            "cache": cache,
        }
        return {
            "indexed_attention": create_compression_mask(**q4_mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**q4_mask_kwargs),
        }

    mask_kwargs = {
        "config": model.config,
        "inputs_embeds": embed_states,
        "attention_mask": None,
        "cache": cache,
        "position_ids": text_pos,
    }
    mapping: dict[str, torch.Tensor | None] = {
        "full_attention": create_causal_mask(**mask_kwargs),
    }
    if adapter.has_linear_attention:
        mapping["linear_attention"] = create_recurrent_attention_mask(**mask_kwargs)
    if getattr(model, "has_sliding_layers", False):
        mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    return mapping


def _prepare_ple_input_ids(
    model: Any,
    tokens: torch.Tensor,
    conv_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    if not getattr(model.config, "ple_layer_ids", None):
        return None
    ple_input_ids = tokens
    if conv_mask is not None:
        eos_token_id = model.config.eos_token_id
        eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_token_id)
    return ple_input_ids


def _run_hyper_connection_layer_body(
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache: DynamicCache | None,
) -> torch.Tensor:
    normed, hyper_input, injection_weights = layer.attn_hyper_connection(hidden_states)
    if layer.layer_type == "linear_attention":
        attn_out = layer.linear_attn(normed, cache=cache, attention_mask=conv_mask)
    else:
        attn_out, _ = layer.self_attn(
            normed,
            position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
        )
    injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)

    normed, hyper_input, injection_weights = layer.mlp_hyper_connection(hidden_states)
    mlp_out = layer.mlp(normed)
    injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def _run_decoder_layer(
    adapter: _TorchFamilyAdapter,
    model: Any,
    layer: Any,
    layer_idx: int,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    causal_mask_mapping: Mapping[str, torch.Tensor | None],
    text_pos: torch.Tensor,
    cache: DynamicCache | None,
    use_cache: bool,
    ple_input_ids: torch.Tensor | None,
    ple_already_applied: bool = False,
) -> torch.Tensor:
    if adapter.uses_hyper_connections:
        attn_mask = causal_mask_mapping["indexed_attention"]
        conv_mask = causal_mask_mapping["linear_attention"]
        if ple_already_applied:
            return _run_hyper_connection_layer_body(
                layer,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attn_mask,
                conv_mask=conv_mask,
                cache=cache,
            )
        extra_kwargs = {"ple_input_ids": ple_input_ids} if ple_input_ids is not None else {}
        return layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attn_mask,
            conv_mask=conv_mask,
            cache=cache,
            **extra_kwargs,
        )

    layer_type = model.config.layer_types[layer_idx]
    return layer(
        hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=causal_mask_mapping[layer_type],
        position_ids=text_pos,
        cache=cache,
        use_cache=use_cache,
    )


def _norm_for_attention(adapter: _TorchFamilyAdapter, layer: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    if adapter.uses_hyper_connections:
        normed, _, _ = layer.attn_hyper_connection(hidden_states)
        return normed
    return layer.input_layernorm(hidden_states)


def _compute_qk_for_layer(
    adapter: _TorchFamilyAdapter,
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    normed = _norm_for_attention(adapter, layer, hidden_states)
    attn = layer.self_attn
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    if adapter.has_gated_q:
        q_proj, _gate = torch.chunk(
            attn.q_proj(normed).view(*input_shape, -1, attn.head_dim * 2),
            2,
            dim=-1,
        )
        q_raw = q_proj.view(hidden_shape)
    else:
        q_raw = attn.q_proj(normed).view(hidden_shape)

    k_raw = attn.k_proj(normed).view(hidden_shape)
    if adapter.has_qk_norm:
        q_raw = attn.q_norm(q_raw)
        k_raw = attn.k_norm(k_raw)

    query_states = q_raw.transpose(1, 2)
    key_states = k_raw.transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = adapter.apply_rope(query_states, key_states, cos, sin)
    return query_states, key_states


def _compute_k_only_for_layer(
    adapter: _TorchFamilyAdapter,
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    normed = _norm_for_attention(adapter, layer, hidden_states)
    attn = layer.self_attn
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    k_raw = attn.k_proj(normed).view(hidden_shape)
    if adapter.has_qk_norm:
        k_raw = attn.k_norm(k_raw)
    key_states = k_raw.transpose(1, 2)

    cos, sin = position_embeddings
    _, key_states = adapter.apply_rope(key_states, key_states, cos, sin)
    return key_states


def _cue_logits(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cue_rel_positions: Sequence[int],
    cue_abs_positions: Sequence[int],
    num_kv_groups: int,
    scaling: float,
) -> np.ndarray:
    """Compute causal O(H * C * N) attention logits for cue positions only (never N x N)."""
    device = query_states.device
    cue_rel_idx = torch.tensor(cue_rel_positions, dtype=torch.long, device=device)
    q_cue = query_states[:, :, cue_rel_idx, :].float()
    k_rep = repeat_kv(key_states, num_kv_groups).float()

    logits = torch.matmul(q_cue, k_rep.transpose(-2, -1)) * scaling

    total_len = k_rep.shape[2]
    pos_col = torch.tensor(cue_abs_positions, dtype=torch.long, device=device).unsqueeze(1)
    k_row = torch.arange(total_len, dtype=torch.long, device=device).unsqueeze(0)
    causal_mask = k_row > pos_col
    logits = logits.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    return logits[0].detach().cpu().numpy().astype(np.float32, copy=False)


def _select_local_shards(snap_dir: Path, loaded_layers: int) -> tuple[list[Path], int]:
    index_path = snap_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        sf_files = sorted(snap_dir.glob("*.safetensors"))
        return sf_files, len(sf_files)
    index_data = json.loads(index_path.read_text())
    required_shards, total_shards = select_required_safetensors_files(
        index_data, loaded_layers, should_keep_torch_weight_key
    )
    return [snap_dir / shard for shard in required_shards], total_shards


def _fetch_optional_hf_index(resolved_model_id: str, *, local_files_only: bool) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download

    try:
        idx_path = Path(
            hf_hub_download(resolved_model_id, "model.safetensors.index.json", local_files_only=local_files_only)
        )
        return json.loads(idx_path.read_text())
    except Exception as exc:
        if _is_missing_hf_entry_error(exc):
            return None
        raise


def _classify_skipped_key(key: str) -> str:
    if key.startswith(("model.visual.", "visual.")):
        return "visual"
    if key.startswith("mtp."):
        return "mtp"
    if _LAYER_KEY_RE.match(key):
        return "upper"
    return "other"


def _assemble_ngram_shards(
    ngram_shards: Mapping[str, Mapping[int, torch.Tensor]],
    text_config: Any,
) -> tuple[dict[str, torch.Tensor], int]:
    assembled: dict[str, torch.Tensor] = {}
    params = 0
    expected_parts = getattr(text_config, "split_ngram_parts", None)
    for base_prefix, parts in ngram_shards.items():
        actual_indices = sorted(parts)
        expected_indices = list(range(len(parts)))
        if actual_indices != expected_indices:
            raise RuntimeError(
                f"Non-contiguous ngram_embedding shards for '{base_prefix}': got {actual_indices[:8]}"
            )
        if expected_parts is not None and len(parts) != int(expected_parts):
            raise RuntimeError(
                f"Expected {expected_parts} ngram_embedding shards for '{base_prefix}', got {len(parts)}"
            )
        merged = torch.cat([parts[idx] for idx in expected_indices], dim=0)
        assembled[f"{base_prefix}.weight"] = merged
        params += int(merged.numel())
    return assembled, params


def _load_truncated_safetensors(
    sf_files: Sequence[Path],
    *,
    text_config: Any,
    loaded_layers: int,
    resolved_device: torch.device,
    resolved_dtype: torch.dtype,
    loaded_shards: int,
    total_shards: int,
) -> tuple[dict[str, torch.Tensor], ModelLoadStats]:
    state_dict: dict[str, torch.Tensor] = {}
    ngram_shards: dict[str, dict[int, torch.Tensor]] = {}
    skipped = {"visual": 0, "mtp": 0, "upper": 0, "other": 0}
    loaded_params = 0

    for sf_path in sf_files:
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if not should_keep_torch_weight_key(key, loaded_layers):
                    skipped[_classify_skipped_key(key)] += 1
                    continue
                tensor = sf.get_tensor(key)
                if tensor.is_floating_point() and tensor.dtype != resolved_dtype:
                    tensor = tensor.to(dtype=resolved_dtype)
                target_key = strip_text_model_prefix(key)
                ngram_match = _NGRAM_SHARD_KEY_RE.match(target_key)
                if ngram_match is not None:
                    bucket = ngram_shards.setdefault(ngram_match.group(1), {})
                    shard_idx = int(ngram_match.group(2))
                    if shard_idx in bucket:
                        raise RuntimeError(f"Duplicate ngram_embedding shard {shard_idx} for '{ngram_match.group(1)}'")
                    bucket[shard_idx] = tensor
                    continue
                # Qwen4 PLE ngram tables stay on CPU (matching transformers force_cpu=True).
                if resolved_device.type != "cpu" and not target_key.endswith("ngram_embedding.weight"):
                    tensor = tensor.to(device=resolved_device)
                state_dict[target_key] = tensor
                loaded_params += int(tensor.numel())

    merged_ngrams, ngram_params = _assemble_ngram_shards(ngram_shards, text_config)
    state_dict.update(merged_ngrams)
    loaded_params += ngram_params
    stats = ModelLoadStats(
        loaded_layers=loaded_layers,
        loaded_tensors=len(state_dict),
        loaded_params=loaded_params,
        skipped_tensors=sum(skipped.values()),
        skipped_visual=skipped["visual"],
        skipped_mtp=skipped["mtp"],
        skipped_upper_layers=skipped["upper"],
        skipped_other=skipped["other"],
        loaded_shards=loaded_shards,
        total_shards=total_shards,
    )
    return state_dict, stats


def _validate_and_assign_state_dict(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    adapter: _TorchFamilyAdapter,
) -> None:
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(
            f"Unexpected keys while loading truncated {adapter.model_cls.__name__}: {unexpected[:5]}"
        )
    bad_missing = [
        k
        for k in missing
        if not any(k == prefix or k.startswith(prefix) for prefix in adapter.optional_missing_key_prefixes)
    ]
    if bad_missing:
        raise RuntimeError(
            f"Missing required keys in truncated {adapter.model_cls.__name__}: {bad_missing[:5]}"
        )


class TorchSpotlightBackend:
    """PyTorch backend for truncated multi-family attention highlighting up to 1M context."""

    backend_name = "torch"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_depth: Depth = Depth.MAX,
        device: str | None = "auto",
        dtype: torch.dtype | None = None,
        cue_mode: str = "query_and_cue",
        local_files_only: bool = False,
        context_length: int | None = None,
        prefill_chunk_size: int = 4096,
    ) -> None:
        if prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")

        resolved_model_id, resolved_ctx = resolve_model_preset(model_id, context_length)
        self.model_id = resolved_model_id
        self.max_depth = max_depth
        self.cue_mode = cue_mode
        self.prefill_chunk_size = prefill_chunk_size

        resolved_device, resolved_dtype = _default_device_and_dtype(device, dtype)
        self._device = resolved_device
        self._dtype = resolved_dtype
        self.device = str(resolved_device)

        snap_dir, raw_cfg, sf_files, loaded_shards, total_shards = self._resolve_checkpoint_files(
            resolved_model_id, resolved_ctx, max_depth, local_files_only=local_files_only
        )
        adapter = self._adapter
        text_config = truncate_torch_text_config(raw_cfg, self.loaded_layers, context_length=resolved_ctx)
        self.tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))

        # Construct on meta device so unused weights are never allocated in RAM.
        with torch.device("meta"):
            model = adapter.model_cls(text_config)

        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files found in {snap_dir}")

        state_dict, self.load_stats = _load_truncated_safetensors(
            sf_files,
            text_config=text_config,
            loaded_layers=self.loaded_layers,
            resolved_device=resolved_device,
            resolved_dtype=resolved_dtype,
            loaded_shards=loaded_shards,
            total_shards=total_shards,
        )
        _validate_and_assign_state_dict(model, state_dict, adapter)

        # Materialize non-persistent RoPE buffers on the target device.
        model.rotary_emb = adapter.rotary_cls(config=text_config).to(device=resolved_device)
        model.eval()
        self.model = model
        self.last_layers_executed = 0

    def _resolve_checkpoint_files(
        self,
        resolved_model_id: str,
        resolved_ctx: int | None,
        max_depth: Depth,
        *,
        local_files_only: bool,
    ) -> tuple[Path, dict[str, Any], list[Path], int, int]:
        model_path = Path(resolved_model_id)
        if model_path.is_dir():
            raw_cfg = json.loads((model_path / "config.json").read_text())
            self.model_spec = parse_model_spec(raw_cfg, resolved_model_id, context_length=resolved_ctx)
            self._bind_model_spec(self.model_spec, max_depth)
            sf_files, total_shards = _select_local_shards(model_path, self.loaded_layers)
            return model_path, raw_cfg, sf_files, len(sf_files), total_shards

        from huggingface_hub import hf_hub_download, snapshot_download

        cfg_path = Path(hf_hub_download(resolved_model_id, "config.json", local_files_only=local_files_only))
        raw_cfg = json.loads(cfg_path.read_text())
        self.model_spec = parse_model_spec(raw_cfg, resolved_model_id, context_length=resolved_ctx)
        self._bind_model_spec(self.model_spec, max_depth)

        index_data = _fetch_optional_hf_index(resolved_model_id, local_files_only=local_files_only)
        if index_data is not None:
            required_shards, total_shards = select_required_safetensors_files(
                index_data, self.loaded_layers, should_keep_torch_weight_key
            )
            snap_dir = Path(
                snapshot_download(
                    resolved_model_id,
                    allow_patterns=[*_SHARD_ALLOW_BASE_PATTERNS, *required_shards],
                    local_files_only=local_files_only,
                )
            )
            sf_files = [snap_dir / shard for shard in required_shards]
            return snap_dir, raw_cfg, sf_files, len(sf_files), total_shards

        snap_dir = Path(
            snapshot_download(
                resolved_model_id,
                ignore_patterns=["*.md", "preprocessor_config.json", "video_preprocessor_config.json"],
                local_files_only=local_files_only,
            )
        )
        sf_files = sorted(snap_dir.glob("*.safetensors"))
        return snap_dir, raw_cfg, sf_files, len(sf_files), len(sf_files)

    def _bind_model_spec(self, spec: ModelSpec, max_depth: Depth) -> None:
        self.model_spec = spec
        self.architecture = spec.architecture
        self.depth_profiles = spec.depth_profiles
        self.context_length = spec.context.effective_context_length
        self.loaded_layers = spec.depth_profiles[max_depth].stop_layer
        self._adapter = _FAMILY_ADAPTERS[spec.architecture]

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

    @classmethod
    def from_model(
        cls,
        model: Any,
        tokenizer: Any,
        model_id: str = "synthetic-model",
        cue_mode: str = "query_and_cue",
        context_length: int | None = None,
        prefill_chunk_size: int = 4096,
    ) -> TorchSpotlightBackend:
        """Build a backend directly around an in-memory transformers model (for unit tests)."""
        if prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")
        inst = cls.__new__(cls)
        inst.model = model.eval()
        inst.tokenizer = tokenizer
        inst.model_id = model_id
        inst.cue_mode = cue_mode
        inst.prefill_chunk_size = prefill_chunk_size
        inst.max_depth = Depth.MAX
        spec = parse_model_spec(model.config.to_dict(), model_id=model_id, context_length=context_length)
        inst._bind_model_spec(spec, Depth.MAX)
        inst.loaded_layers = len(model.layers)
        first_param = next(model.parameters())
        inst._device = first_param.device
        inst._dtype = first_param.dtype
        inst.device = str(first_param.device)
        inst.last_layers_executed = 0
        loaded_params = sum(int(p.numel()) for p in model.parameters())
        inst.load_stats = ModelLoadStats(
            loaded_layers=inst.loaded_layers,
            loaded_tensors=sum(1 for _ in model.parameters()),
            loaded_params=loaded_params,
            skipped_tensors=0,
            skipped_visual=0,
            skipped_mtp=0,
            skipped_upper_layers=0,
            skipped_other=0,
            loaded_shards=1,
            total_shards=1,
        )
        return inst

    def _prepare_step_inputs(
        self,
        token_ids: list[int],
        start_pos: int,
        cache: DynamicCache | None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        dict[str, torch.Tensor | None],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        tokens = torch.tensor([token_ids], dtype=torch.long, device=self._device)
        embed_states = self.model.embed_tokens(tokens)
        text_pos, rope_pos = _build_position_ids(self._adapter, 1, len(token_ids), start_pos, self._device)
        position_embeddings = self.model.rotary_emb(embed_states, rope_pos)
        causal_mask_mapping = _build_causal_mask_mapping(
            self._adapter, self.model, embed_states, text_pos, cache=cache
        )
        conv_mask = causal_mask_mapping.get("linear_attention")
        ple_input_ids = _prepare_ple_input_ids(self.model, tokens, conv_mask)
        hidden_states = (
            embed_states.repeat(1, 1, self.model.config.hc_count)
            if self._adapter.uses_hyper_connections
            else embed_states
        )
        return hidden_states, position_embeddings, causal_mask_mapping, text_pos, conv_mask, ple_input_ids

    def _apply_layer_ple(
        self,
        layer: Any,
        hidden_states: torch.Tensor,
        ple_input_ids: torch.Tensor | None,
        cache: DynamicCache | None,
        conv_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, bool]:
        if self._adapter.uses_hyper_connections and getattr(layer, "ple", None) is not None:
            return hidden_states + layer.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask), True
        return hidden_states, False

    def _run_full_and_capture(
        self,
        input_ids: list[int],
        cue_positions: list[int],
        profile: DepthProfile,
    ) -> dict[int, np.ndarray]:
        read_set = set(profile.read_layers)
        captured: dict[int, np.ndarray] = {}

        with torch.inference_mode():
            hidden_states, pos_emb, mask_map, text_pos, conv_mask, ple_ids = self._prepare_step_inputs(
                input_ids, 0, cache=None
            )
            layers_run = 0
            for layer_idx in range(profile.stop_layer):
                layer = self.model.layers[layer_idx]
                layers_run = layer_idx + 1
                ple_applied = False
                if layer_idx in read_set:
                    hidden_states, ple_applied = self._apply_layer_ple(layer, hidden_states, ple_ids, None, conv_mask)
                    q, k = _compute_qk_for_layer(self._adapter, layer, hidden_states, pos_emb)
                    captured[layer_idx] = _cue_logits(
                        q, k, cue_positions, cue_positions, layer.self_attn.num_key_value_groups, layer.self_attn.scaling
                    )
                    if layer_idx == profile.stop_layer - 1:
                        break
                hidden_states = _run_decoder_layer(
                    self._adapter,
                    self.model,
                    layer,
                    layer_idx,
                    hidden_states,
                    position_embeddings=pos_emb,
                    causal_mask_mapping=mask_map,
                    text_pos=text_pos,
                    cache=None,
                    use_cache=False,
                    ple_input_ids=ple_ids,
                    ple_already_applied=ple_applied,
                )
            self.last_layers_executed = layers_run

        return captured

    def _prefill_chunk(
        self,
        chunk_ids: list[int],
        start: int,
        last_idx: int,
        capture_last: bool,
        prefix_cache: DynamicCache,
    ) -> torch.Tensor | None:
        hidden_states, pos_emb, mask_map, text_pos, conv_mask, ple_ids = self._prepare_step_inputs(
            chunk_ids, start, cache=prefix_cache
        )
        for layer_idx in range(last_idx):
            hidden_states = _run_decoder_layer(
                self._adapter,
                self.model,
                self.model.layers[layer_idx],
                layer_idx,
                hidden_states,
                position_embeddings=pos_emb,
                causal_mask_mapping=mask_map,
                text_pos=text_pos,
                cache=prefix_cache,
                use_cache=True,
                ple_input_ids=ple_ids,
            )
        if not capture_last:
            return None
        last_layer = self.model.layers[last_idx]
        hidden_states, _ = self._apply_layer_ple(last_layer, hidden_states, ple_ids, prefix_cache, conv_mask)
        return _compute_k_only_for_layer(self._adapter, last_layer, hidden_states, pos_emb)

    def _prefill_prefix(
        self,
        prefix_ids: list[int],
        profile: DepthProfile,
    ) -> tuple[DynamicCache, dict[int, torch.Tensor]]:
        if self.prefill_chunk_size < 1:
            raise ValueError(f"prefill_chunk_size must be >= 1, got {self.prefill_chunk_size}")
        prefix_cache = DynamicCache(config=self.model.config)
        prefix_last_k: dict[int, torch.Tensor] = {}
        last_idx = profile.stop_layer - 1
        capture_last = last_idx in set(profile.read_layers)
        last_k_chunks: list[torch.Tensor] = []

        with torch.inference_mode():
            for start in range(0, len(prefix_ids), self.prefill_chunk_size):
                chunk_ids = prefix_ids[start : start + self.prefill_chunk_size]
                chunk_k = self._prefill_chunk(chunk_ids, start, last_idx, capture_last, prefix_cache)
                if chunk_k is not None:
                    last_k_chunks.append(chunk_k)
            if last_k_chunks:
                prefix_last_k[last_idx] = (
                    last_k_chunks[0] if len(last_k_chunks) == 1 else torch.cat(last_k_chunks, dim=2)
                )

        return prefix_cache, prefix_last_k

    def _capture_suffix_read_layer(
        self,
        layer_idx: int,
        layer: Any,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        prefix_last_k: dict[int, torch.Tensor],
        suffix_cache: DynamicCache,
        cue_rel_positions: list[int],
        cue_abs_positions: list[int],
    ) -> np.ndarray:
        q_suf, k_suf = _compute_qk_for_layer(self._adapter, layer, hidden_states, pos_emb)
        if layer_idx in prefix_last_k:
            k_pref = prefix_last_k[layer_idx]
        else:
            k_pref = getattr(suffix_cache.layers[layer_idx], "keys")
            if k_pref is None:
                raise RuntimeError(f"Missing cached keys for layer {layer_idx}")
        k_full = torch.cat([k_pref, k_suf], dim=2)
        return _cue_logits(
            q_suf,
            k_full,
            cue_rel_positions=cue_rel_positions,
            cue_abs_positions=cue_abs_positions,
            num_kv_groups=layer.self_attn.num_key_value_groups,
            scaling=layer.self_attn.scaling,
        )

    def _run_suffix_with_cache(
        self,
        suffix_ids: list[int],
        cue_rel_positions: list[int],
        prefix_len: int,
        prefix_cache: DynamicCache,
        prefix_last_k: dict[int, torch.Tensor],
        profile: DepthProfile,
        copy_cache: bool = True,
    ) -> dict[int, np.ndarray]:
        suffix_cache = copy.deepcopy(prefix_cache) if copy_cache else prefix_cache
        read_set = set(profile.read_layers)
        captured: dict[int, np.ndarray] = {}
        cue_abs_positions = [prefix_len + idx for idx in cue_rel_positions]

        with torch.inference_mode():
            hidden_states, pos_emb, mask_map, text_pos, conv_mask, ple_ids = self._prepare_step_inputs(
                suffix_ids, prefix_len, cache=suffix_cache
            )
            layers_run = 0
            for layer_idx in range(profile.stop_layer):
                layer = self.model.layers[layer_idx]
                layers_run = layer_idx + 1
                ple_applied = False
                if layer_idx in read_set:
                    hidden_states, ple_applied = self._apply_layer_ple(
                        layer, hidden_states, ple_ids, suffix_cache, conv_mask
                    )
                    captured[layer_idx] = self._capture_suffix_read_layer(
                        layer_idx,
                        layer,
                        hidden_states,
                        pos_emb,
                        prefix_last_k,
                        suffix_cache,
                        cue_rel_positions,
                        cue_abs_positions,
                    )
                    if layer_idx == profile.stop_layer - 1:
                        break
                hidden_states = _run_decoder_layer(
                    self._adapter,
                    self.model,
                    layer,
                    layer_idx,
                    hidden_states,
                    position_embeddings=pos_emb,
                    causal_mask_mapping=mask_map,
                    text_pos=text_pos,
                    cache=suffix_cache,
                    use_cache=True,
                    ple_input_ids=ple_ids,
                    ple_already_applied=ple_applied,
                )
            self.last_layers_executed = layers_run

        return captured

    def _capture_query_probs(
        self,
        lines: list[str],
        queries: list[str],
        profile: DepthProfile,
        subtract_neutral: bool = False,
        cue_mode: str | None = None,
        use_prefix_cache: bool = True,
    ) -> tuple[TokenLineMap, list[np.ndarray], np.ndarray | None, int]:
        if profile.stop_layer > self.loaded_layers:
            raise ValueError(
                f"Requested depth {profile.depth.value} requires {profile.stop_layer} layers, "
                f"but only {self.loaded_layers} are loaded."
            )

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

        total_suffix_runs = len(queries) + (1 if subtract_neutral else 0)
        needs_chunking = prefix_len > self.prefill_chunk_size
        can_use_prefix_cache = use_prefix_cache and prefix_len > 0 and (total_suffix_runs > 1 or needs_chunking)

        prefix_cache: DynamicCache | None = None
        prefix_last_k: dict[int, torch.Tensor] = {}
        if can_use_prefix_cache:
            prefix_cache, prefix_last_k = self._prefill_prefix(prefix_ids, profile)

        copy_cache = total_suffix_runs > 1

        def run_encoded_suffix(suffix_ids: list[int], cue_rel: list[int]) -> tuple[np.ndarray, int]:
            if can_use_prefix_cache and prefix_cache is not None:
                layer_logits = self._run_suffix_with_cache(
                    suffix_ids,
                    cue_rel,
                    prefix_len,
                    prefix_cache,
                    prefix_last_k,
                    profile,
                    copy_cache=copy_cache,
                )
            else:
                cue_pos = [prefix_len + idx for idx in cue_rel]
                layer_logits = self._run_full_and_capture(prefix_ids + suffix_ids, cue_pos, profile)
            probs = np.stack(
                [softmax_and_mask_prefix(layer_logits[l], token_map)[..., :prefix_len] for l in profile.read_layers],
                axis=0,
            )
            return probs, len(suffix_ids)

        neutral_probs: np.ndarray | None = None
        if encoded_neutral is not None:
            neutral_probs, _ = run_encoded_suffix(*encoded_neutral)

        query_probs: list[np.ndarray] = []
        total_tokens = prefix_len
        for suffix_ids, cue_rel in encoded_queries:
            probs, suf_len = run_encoded_suffix(suffix_ids, cue_rel)
            total_tokens += suf_len
            query_probs.append(probs)

        return token_map, query_probs, neutral_probs, total_tokens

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
        """Score lines and optionally return per-(layer, head) line score matrices for diagnostics."""
        t0 = time.perf_counter()
        token_map, query_probs, neutral_probs, total_tokens = self._capture_query_probs(
            lines=lines,
            queries=queries,
            profile=profile,
            subtract_neutral=subtract_neutral,
            cue_mode=cue_mode,
            use_prefix_cache=use_prefix_cache,
        )

        head_weight_arr = None
        if profile.head_weights is not None:
            head_weight_arr = np.array([profile.head_weights[l] for l in profile.read_layers], dtype=np.float64)

        all_scores: list[list[float]] = []
        per_head_list: list[np.ndarray] | None = [] if include_per_head else None

        for probs in query_probs:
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


TorchQwen35Backend = TorchSpotlightBackend

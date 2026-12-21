from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

from spotlight_mini.prompt import NEUTRAL_QUERY, encode_document_prefix, encode_query_suffix
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    per_head_line_scores,
    softmax_and_mask_prefix,
)
from spotlight_mini.types import (
    DEFAULT_MODEL_ID,
    DEPTH_PROFILES,
    Depth,
    DepthProfile,
    LinePooling,
    ModelLoadStats,
    SpotlightResponse,
    TokenLineMap,
)

_LAYER_KEY_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.")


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
    """Map Qwen3.5 checkpoint keys onto Qwen3_5TextModel parameter names."""
    for prefix in ("model.language_model.", "language_model.", "model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def truncate_torch_text_config(raw_config: dict[str, Any], stop_layer: int) -> Qwen3_5TextConfig:
    """Extract Qwen3.5 text_config truncated to stop_layer, dropping vision config."""
    text_cfg = dict(raw_config.get("text_config", raw_config))
    text_cfg["num_hidden_layers"] = stop_layer
    if "layer_types" in text_cfg and isinstance(text_cfg["layer_types"], list):
        text_cfg["layer_types"] = list(text_cfg["layer_types"][:stop_layer])
    text_cfg.pop("vision_config", None)
    text_cfg.pop("dtype", None)
    config = Qwen3_5TextConfig(**text_cfg)
    config._attn_implementation = "sdpa"
    return config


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
        # bfloat16 matches Qwen3.5-2B-Base native weights and runs fast on AVX512-BF16 CPUs
        resolved_dtype = torch.bfloat16
    return resolved_device, resolved_dtype


def _build_mrope_position_ids(
    batch_size: int,
    seq_len: int,
    past_seen_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (text_position_ids, mrope_3d_position_ids) matching Qwen3_5TextModel.forward."""
    base = torch.arange(past_seen_tokens, past_seen_tokens + seq_len, device=device, dtype=torch.long)
    text_pos = base.unsqueeze(0).expand(batch_size, -1)
    mrope_pos = base.view(1, 1, -1).expand(3, batch_size, -1)
    return text_pos, mrope_pos


def _compute_qk_for_layer(
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute post-norm, post-RoPE (Q, K) for a full-attention Qwen3_5DecoderLayer."""
    normed = layer.input_layernorm(hidden_states)
    attn = layer.self_attn
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    query_states, _gate = torch.chunk(
        attn.q_proj(normed).view(*input_shape, -1, attn.head_dim * 2),
        2,
        dim=-1,
    )
    query_states = attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    return query_states, key_states


def _compute_k_only_for_layer(
    layer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Compute only post-norm, post-RoPE K for a full-attention layer (used for prefix early-exit)."""
    normed = layer.input_layernorm(hidden_states)
    attn = layer.self_attn
    input_shape = normed.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    key_states = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)
    cos, sin = position_embeddings
    _, key_states = apply_rotary_pos_emb(key_states, key_states, cos, sin)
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


class TorchQwen35Backend:
    """PyTorch backend for truncated Qwen3.5-2B-Base attention highlighting."""

    backend_name = "torch"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_depth: Depth = Depth.MAX,
        device: str | None = "auto",
        dtype: torch.dtype | None = None,
        cue_mode: str = "query_and_cue",
        local_files_only: bool = False,
    ) -> None:
        from huggingface_hub import snapshot_download

        self.model_id = model_id
        self.max_depth = max_depth
        self.cue_mode = cue_mode
        self.loaded_layers = DEPTH_PROFILES[max_depth].stop_layer

        resolved_device, resolved_dtype = _default_device_and_dtype(device, dtype)
        self._device = resolved_device
        self._dtype = resolved_dtype
        self.device = str(resolved_device)

        model_path = Path(model_id)
        if model_path.is_dir():
            snap_dir = model_path
        else:
            snap_dir = Path(
                snapshot_download(
                    model_id,
                    ignore_patterns=[
                        "*.md",
                        "preprocessor_config.json",
                        "video_preprocessor_config.json",
                    ],
                    local_files_only=local_files_only,
                )
            )

        raw_cfg = json.loads((snap_dir / "config.json").read_text())
        text_config = truncate_torch_text_config(raw_cfg, self.loaded_layers)
        self.tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))

        # Construct on meta device so unused weights are never allocated in RAM.
        with torch.device("meta"):
            model = Qwen3_5TextModel(text_config)

        state_dict: dict[str, torch.Tensor] = {}
        skipped_visual = skipped_mtp = skipped_upper = skipped_other = 0
        loaded_params = 0

        sf_files = sorted(snap_dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files found in {snap_dir}")

        for sf_path in sf_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    if not should_keep_torch_weight_key(key, self.loaded_layers):
                        if key.startswith(("model.visual.", "visual.")):
                            skipped_visual += 1
                        elif key.startswith("mtp."):
                            skipped_mtp += 1
                        elif _LAYER_KEY_RE.match(key):
                            skipped_upper += 1
                        else:
                            skipped_other += 1
                        continue

                    tensor = sf.get_tensor(key)
                    if tensor.is_floating_point() and tensor.dtype != resolved_dtype:
                        tensor = tensor.to(dtype=resolved_dtype)
                    if resolved_device.type != "cpu":
                        tensor = tensor.to(device=resolved_device)
                    target_key = strip_text_model_prefix(key)
                    state_dict[target_key] = tensor
                    loaded_params += int(tensor.numel())

        missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
        if unexpected:
            raise RuntimeError(f"Unexpected keys while loading truncated Qwen3_5TextModel: {unexpected[:5]}")
        # Only the final RMSNorm (never executed during attention extraction) may remain missing.
        bad_missing = [k for k in missing if k != "norm.weight"]
        if bad_missing:
            raise RuntimeError(f"Missing required keys in truncated Qwen3_5TextModel: {bad_missing[:5]}")

        # Materialize non-persistent RoPE buffers on the target device.
        model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_config).to(device=resolved_device)
        model.eval()
        self.model = model
        self.last_layers_executed = 0

        self.load_stats = ModelLoadStats(
            loaded_layers=self.loaded_layers,
            loaded_tensors=len(state_dict),
            loaded_params=loaded_params,
            skipped_tensors=skipped_visual + skipped_mtp + skipped_upper + skipped_other,
            skipped_visual=skipped_visual,
            skipped_mtp=skipped_mtp,
            skipped_upper_layers=skipped_upper,
            skipped_other=skipped_other,
        )

    @classmethod
    def from_model(
        cls,
        model: Qwen3_5TextModel,
        tokenizer: Any,
        model_id: str = "synthetic-qwen3.5",
        cue_mode: str = "query_and_cue",
    ) -> TorchQwen35Backend:
        """Build a backend directly around an in-memory Qwen3_5TextModel (for unit tests)."""
        inst = cls.__new__(cls)
        inst.model = model.eval()
        inst.tokenizer = tokenizer
        inst.model_id = model_id
        inst.cue_mode = cue_mode
        inst.loaded_layers = len(model.layers)
        first_param = next(model.parameters())
        inst._device = first_param.device
        inst._dtype = first_param.dtype
        inst.device = str(first_param.device)
        inst.max_depth = Depth.MAX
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
        )
        return inst

    def _run_full_and_capture(
        self,
        input_ids: list[int],
        cue_positions: list[int],
        profile: DepthProfile,
    ) -> dict[int, np.ndarray]:
        tokens = torch.tensor([input_ids], dtype=torch.long, device=self._device)
        read_set = set(profile.read_layers)
        captured: dict[int, np.ndarray] = {}

        with torch.inference_mode():
            hidden_states = self.model.embed_tokens(tokens)
            text_pos, mrope_pos = _build_mrope_position_ids(1, len(input_ids), 0, self._device)
            position_embeddings = self.model.rotary_emb(hidden_states, mrope_pos)
            mask_kwargs = {
                "config": self.model.config,
                "inputs_embeds": hidden_states,
                "attention_mask": None,
                "cache": None,
                "position_ids": text_pos,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

            layers_run = 0
            for layer_idx in range(profile.stop_layer):
                layer = self.model.layers[layer_idx]
                layers_run = layer_idx + 1
                if layer_idx in read_set:
                    q, k = _compute_qk_for_layer(layer, hidden_states, position_embeddings)
                    captured[layer_idx] = _cue_logits(
                        q,
                        k,
                        cue_rel_positions=cue_positions,
                        cue_abs_positions=cue_positions,
                        num_kv_groups=layer.self_attn.num_key_value_groups,
                        scaling=layer.self_attn.scaling,
                    )
                    if layer_idx == profile.stop_layer - 1:
                        break

                layer_type = self.model.config.layer_types[layer_idx]
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[layer_type],
                    position_ids=text_pos,
                    cache=None,
                    use_cache=False,
                )

            self.last_layers_executed = layers_run

        return captured

    def _prefill_prefix(
        self,
        prefix_ids: list[int],
        profile: DepthProfile,
    ) -> tuple[DynamicCache, dict[int, torch.Tensor]]:
        """Run shared document prefix once through layers 0..stop_layer-1 for multi-suffix reuse."""
        tokens = torch.tensor([prefix_ids], dtype=torch.long, device=self._device)
        prefix_cache = DynamicCache(config=self.model.config)
        prefix_last_k: dict[int, torch.Tensor] = {}

        with torch.inference_mode():
            hidden_states = self.model.embed_tokens(tokens)
            text_pos, mrope_pos = _build_mrope_position_ids(1, len(prefix_ids), 0, self._device)
            position_embeddings = self.model.rotary_emb(hidden_states, mrope_pos)
            mask_kwargs = {
                "config": self.model.config,
                "inputs_embeds": hidden_states,
                "attention_mask": None,
                "cache": prefix_cache,
                "position_ids": text_pos,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

            last_idx = profile.stop_layer - 1
            for layer_idx in range(profile.stop_layer):
                layer = self.model.layers[layer_idx]
                if layer_idx == last_idx:
                    if layer_idx in profile.read_layers:
                        prefix_last_k[layer_idx] = _compute_k_only_for_layer(
                            layer, hidden_states, position_embeddings
                        )
                    break

                layer_type = self.model.config.layer_types[layer_idx]
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[layer_type],
                    position_ids=text_pos,
                    cache=prefix_cache,
                    use_cache=True,
                )

        return prefix_cache, prefix_last_k

    def _run_suffix_with_cache(
        self,
        suffix_ids: list[int],
        cue_rel_positions: list[int],
        prefix_len: int,
        prefix_cache: DynamicCache,
        prefix_last_k: dict[int, torch.Tensor],
        profile: DepthProfile,
    ) -> dict[int, np.ndarray]:
        tokens = torch.tensor([suffix_ids], dtype=torch.long, device=self._device)
        suffix_cache = copy.deepcopy(prefix_cache)
        read_set = set(profile.read_layers)
        captured: dict[int, np.ndarray] = {}
        cue_abs_positions = [prefix_len + idx for idx in cue_rel_positions]

        with torch.inference_mode():
            hidden_states = self.model.embed_tokens(tokens)
            text_pos, mrope_pos = _build_mrope_position_ids(1, len(suffix_ids), prefix_len, self._device)
            position_embeddings = self.model.rotary_emb(hidden_states, mrope_pos)
            mask_kwargs = {
                "config": self.model.config,
                "inputs_embeds": hidden_states,
                "attention_mask": None,
                "cache": suffix_cache,
                "position_ids": text_pos,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

            layers_run = 0
            for layer_idx in range(profile.stop_layer):
                layer = self.model.layers[layer_idx]
                layers_run = layer_idx + 1
                if layer_idx in read_set:
                    q_suf, k_suf = _compute_qk_for_layer(layer, hidden_states, position_embeddings)
                    if layer_idx in prefix_last_k:
                        k_pref = prefix_last_k[layer_idx]
                    else:
                        k_pref = suffix_cache.layers[layer_idx].keys
                    k_full = torch.cat([k_pref, k_suf], dim=2)
                    captured[layer_idx] = _cue_logits(
                        q_suf,
                        k_full,
                        cue_rel_positions=cue_rel_positions,
                        cue_abs_positions=cue_abs_positions,
                        num_kv_groups=layer.self_attn.num_key_value_groups,
                        scaling=layer.self_attn.scaling,
                    )
                    if layer_idx == profile.stop_layer - 1:
                        break

                layer_type = self.model.config.layer_types[layer_idx]
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping[layer_type],
                    position_ids=text_pos,
                    cache=suffix_cache,
                    use_cache=True,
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
        total_suffix_runs = len(queries) + (1 if subtract_neutral else 0)
        can_reuse_prefix = use_prefix_cache and total_suffix_runs > 1 and prefix_len > 0

        prefix_cache: DynamicCache | None = None
        prefix_last_k: dict[int, torch.Tensor] = {}
        if can_reuse_prefix:
            prefix_cache, prefix_last_k = self._prefill_prefix(prefix_ids, profile)

        def run_suffix(query_text: str) -> tuple[np.ndarray, int]:
            suffix_ids, cue_rel = encode_query_suffix(self.tokenizer, query_text, cue_mode=active_cue_mode)
            if can_reuse_prefix and prefix_cache is not None:
                layer_logits = self._run_suffix_with_cache(
                    suffix_ids,
                    cue_rel,
                    prefix_len,
                    prefix_cache,
                    prefix_last_k,
                    profile,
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
        if subtract_neutral:
            neutral_probs, _ = run_suffix(NEUTRAL_QUERY)

        query_probs: list[np.ndarray] = []
        total_tokens = prefix_len
        for query in queries:
            probs, suf_len = run_suffix(query)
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

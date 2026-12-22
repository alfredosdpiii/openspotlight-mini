from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
from typing import Any, Callable, Mapping, Protocol, Sequence


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B-Base"


class Depth(str, Enum):
    LOW = "low"
    MED = "med"
    HIGH = "high"
    MAX = "max"


DEPTH_ORDER: tuple[Depth, ...] = (Depth.LOW, Depth.MED, Depth.HIGH, Depth.MAX)
_DEPTH_RANK: dict[Depth, int] = {depth: idx for idx, depth in enumerate(DEPTH_ORDER)}


def depth_rank(depth: Depth) -> int:
    return _DEPTH_RANK[depth]


class LinePooling(str, Enum):
    MAX = "max"
    TOP_K_MEAN = "top_k_mean"


class ModelArchitecture(str, Enum):
    QWEN3_5_TEXT = "qwen3_5_text"
    QWEN4_MOE_TEXT = "qwen4_moe_text"
    QWEN4_TEXT = "qwen4_text"
    QWEN2 = "qwen2"
    QWEN3 = "qwen3"


_DEFAULT_NATIVE_CONTEXT: dict[ModelArchitecture, int] = {
    ModelArchitecture.QWEN3_5_TEXT: 262_144,
    ModelArchitecture.QWEN4_MOE_TEXT: 1_048_576,
    ModelArchitecture.QWEN4_TEXT: 1_048_576,
    ModelArchitecture.QWEN2: 32_768,
    ModelArchitecture.QWEN3: 40_960,
}

_HYBRID_ARCHITECTURES: tuple[ModelArchitecture, ...] = (
    ModelArchitecture.QWEN3_5_TEXT,
    ModelArchitecture.QWEN4_MOE_TEXT,
    ModelArchitecture.QWEN4_TEXT,
)


@dataclass(frozen=True)
class ContextScalingConfig:
    native_context_length: int
    effective_context_length: int
    rope_type: str
    factor: float


@dataclass(frozen=True)
class DepthProfile:
    depth: Depth
    stop_layer: int
    read_layers: tuple[int, ...]
    head_weights: dict[int, tuple[float, ...]] | None = None


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    architecture: ModelArchitecture
    num_hidden_layers: int
    full_attention_layers: tuple[int, ...]
    context: ContextScalingConfig
    depth_profiles: dict[Depth, DepthProfile]


MODEL_PRESETS: dict[str, tuple[str, int | None]] = {
    "qwen3.5-2b": ("Qwen/Qwen3.5-2B-Base", None),
    "qwen3.5-2b-1m": ("Qwen/Qwen3.5-2B-Base", 1_048_576),
    "qwen3.5-4b-1m": ("Qwen/Qwen3.5-4B-Base", 1_048_576),
    "qwen3.5-9b-1m": ("Qwen/Qwen3.5-9B-Base", 1_048_576),
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B", None),
    "qwen4-35b-a3b-1m": ("Qwen/Qwen4-35B-A3B", 1_048_576),
    "qwen2.5-7b-1m": ("Qwen/Qwen2.5-7B-Instruct-1M", 1_010_000),
    "qwen2.5-14b-1m": ("Qwen/Qwen2.5-14B-Instruct-1M", 1_010_000),
}


def resolve_model_preset(
    model: str,
    context_length: int | None = None,
) -> tuple[str, int | None]:
    if context_length is not None and context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    preset = MODEL_PRESETS.get(model.strip().lower())
    if preset is None:
        return model, context_length
    preset_model_id, preset_ctx = preset
    return preset_model_id, (context_length if context_length is not None else preset_ctx)


def _select_full_attention_read_layers(stop_layer: int) -> tuple[int, ...]:
    if stop_layer <= 4:
        return tuple(range(stop_layer))
    band_start = max(0, stop_layer // 3)
    band_end = stop_layer - 1
    band_size = band_end - band_start + 1
    count = min(6, max(3, round(stop_layer / 6.0)), band_size)
    if count <= 1:
        return (band_end,)
    picked = {
        band_start + round(i * (band_end - band_start) / (count - 1))
        for i in range(count)
    }
    picked.add(band_end)
    return tuple(sorted(picked))


def build_depth_profiles(
    num_hidden_layers: int,
    full_attention_layers: Sequence[int] | None = None,
) -> dict[Depth, DepthProfile]:
    if num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")

    if full_attention_layers is None:
        fa = tuple(range(num_hidden_layers))
    else:
        fa = tuple(sorted({int(idx) for idx in full_attention_layers}))
        if not fa:
            raise ValueError("full_attention_layers must contain at least one layer index")
        if fa[0] < 0 or fa[-1] >= num_hidden_layers:
            raise ValueError(
                f"full_attention_layers indices must lie in [0, {num_hidden_layers - 1}], got {fa}"
            )

    profiles: dict[Depth, DepthProfile] = {}
    if len(fa) < num_hidden_layers:
        ratios = (Fraction(1, 2), Fraction(2, 3), Fraction(5, 6), Fraction(1, 1))
        prev_count = 1
        for depth, ratio in zip(DEPTH_ORDER, ratios):
            raw_count = math.ceil(len(fa) * ratio)
            count = max(prev_count, min(len(fa), max(1, raw_count)))
            prev_count = count
            read_layers = fa[:count]
            profiles[depth] = DepthProfile(
                depth=depth,
                stop_layer=read_layers[-1] + 1,
                read_layers=read_layers,
            )
        return profiles

    fracs = (0.50, 0.67, 0.83, 1.0)
    prev_stop = 1
    for depth, frac in zip(DEPTH_ORDER, fracs):
        raw_stop = round(num_hidden_layers * frac)
        stop_layer = max(prev_stop, min(num_hidden_layers, max(1, raw_stop)))
        prev_stop = stop_layer
        profiles[depth] = DepthProfile(
            depth=depth,
            stop_layer=stop_layer,
            read_layers=_select_full_attention_read_layers(stop_layer),
        )
    return profiles


_RAW_TYPE_TO_ARCH: dict[str, ModelArchitecture] = {
    "qwen3_5_text": ModelArchitecture.QWEN3_5_TEXT,
    "qwen3_5": ModelArchitecture.QWEN3_5_TEXT,
    "qwen4_moe_text": ModelArchitecture.QWEN4_MOE_TEXT,
    "qwen4_moe": ModelArchitecture.QWEN4_MOE_TEXT,
    "qwen4_text": ModelArchitecture.QWEN4_TEXT,
    "qwen4": ModelArchitecture.QWEN4_TEXT,
    "qwen2": ModelArchitecture.QWEN2,
    "qwen3": ModelArchitecture.QWEN3,
}

_ARCH_NAME_RULES: tuple[tuple[tuple[str, ...], ModelArchitecture], ...] = (
    (("qwen4moe", "qwen4_moe"), ModelArchitecture.QWEN4_MOE_TEXT),
    (("qwen4",), ModelArchitecture.QWEN4_TEXT),
    (("qwen3_5", "qwen3.5"), ModelArchitecture.QWEN3_5_TEXT),
    (("qwen3",), ModelArchitecture.QWEN3),
    (("qwen2",), ModelArchitecture.QWEN2),
)


def _match_architecture_names(raw_config: Mapping[str, Any]) -> ModelArchitecture | None:
    architectures = raw_config.get("architectures")
    if not isinstance(architectures, Sequence) or isinstance(architectures, str):
        return None
    arch_names = [str(name).lower() for name in architectures]
    for tokens, arch in _ARCH_NAME_RULES:
        if any(tok in name for name in arch_names for tok in tokens):
            return arch
    return None


def _detect_architecture(raw_config: Mapping[str, Any], text_cfg: Mapping[str, Any], model_id: str) -> ModelArchitecture:
    raw_type = str(text_cfg.get("model_type") or raw_config.get("model_type") or "").strip().lower()
    if raw_type in _RAW_TYPE_TO_ARCH:
        return _RAW_TYPE_TO_ARCH[raw_type]
    if not raw_type:
        matched = _match_architecture_names(raw_config)
        if matched is not None:
            return matched

    supported = ", ".join(a.value for a in ModelArchitecture)
    raise ValueError(
        f"Unsupported model architecture '{raw_type or 'unknown'}' for '{model_id}'; "
        f"supported architectures: {supported}"
    )


def parse_model_spec(
    raw_config: Mapping[str, Any],
    model_id: str,
    context_length: int | None = None,
) -> ModelSpec:
    if context_length is not None and context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")

    nested = raw_config.get("text_config")
    text_cfg: Mapping[str, Any] = nested if isinstance(nested, Mapping) else raw_config
    architecture = _detect_architecture(raw_config, text_cfg, model_id)

    raw_layers = text_cfg.get("num_hidden_layers")
    if raw_layers is None:
        raise ValueError(f"Config for '{model_id}' is missing 'num_hidden_layers'")
    num_hidden_layers = int(raw_layers)
    if num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1 for '{model_id}', got {num_hidden_layers}")

    raw_layer_types = text_cfg.get("layer_types")
    if isinstance(raw_layer_types, Sequence) and not isinstance(raw_layer_types, str) and len(raw_layer_types) > 0:
        fa = tuple(
            idx
            for idx, layer_type in enumerate(raw_layer_types[:num_hidden_layers])
            if layer_type in ("full_attention", "indexed_attention")
        )
        if not fa:
            raise ValueError(
                f"Config for '{model_id}' has no 'full_attention' or 'indexed_attention' layers in layer_types"
            )
    elif architecture in _HYBRID_ARCHITECTURES:
        interval = max(1, int(text_cfg.get("full_attention_interval", 4)))
        fa = tuple(idx for idx in range(num_hidden_layers) if (idx + 1) % interval == 0)
        if not fa:
            fa = (num_hidden_layers - 1,)
    else:
        fa = tuple(range(num_hidden_layers))

    raw_max_pos = text_cfg.get("max_position_embeddings")
    if raw_max_pos is None:
        raw_max_pos = raw_config.get("max_position_embeddings")
    native_ctx = int(raw_max_pos) if raw_max_pos is not None else _DEFAULT_NATIVE_CONTEXT[architecture]
    if native_ctx < 1:
        raise ValueError(f"max_position_embeddings must be >= 1 for '{model_id}', got {native_ctx}")

    if context_length is not None and context_length > native_ctx:
        ctx_cfg = ContextScalingConfig(
            native_context_length=native_ctx,
            effective_context_length=context_length,
            rope_type="yarn",
            factor=float(context_length) / float(native_ctx),
        )
    else:
        ctx_cfg = ContextScalingConfig(
            native_context_length=native_ctx,
            effective_context_length=native_ctx,
            rope_type="native",
            factor=1.0,
        )

    return ModelSpec(
        model_id=model_id,
        architecture=architecture,
        num_hidden_layers=num_hidden_layers,
        full_attention_layers=fa,
        context=ctx_cfg,
        depth_profiles=build_depth_profiles(num_hidden_layers, fa),
    )


def select_required_safetensors_files(
    index_data: Mapping[str, Any],
    stop_layer: int,
    keep_fn: Callable[[str, int], bool],
) -> tuple[list[str], int]:
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError("Invalid safetensors index: missing non-empty 'weight_map'")
    all_shards = {str(shard) for shard in weight_map.values()}
    required = sorted(
        {str(shard) for key, shard in weight_map.items() if keep_fn(str(key), stop_layer)}
    )
    return required, len(all_shards)


DEPTH_PROFILES: dict[Depth, DepthProfile] = build_depth_profiles(24, (3, 7, 11, 15, 19, 23))


def get_depth_profile(
    depth: Depth | str,
    head_weights: dict[int, tuple[float, ...]] | None = None,
) -> DepthProfile:
    parsed = depth if isinstance(depth, Depth) else Depth(depth)
    base = DEPTH_PROFILES[parsed]
    if head_weights is None:
        return base
    return DepthProfile(
        depth=base.depth,
        stop_layer=base.stop_layer,
        read_layers=base.read_layers,
        head_weights=head_weights,
    )


def resolve_backend_depth_profile(
    backend: Any,
    depth: Depth | str,
    head_weights: dict[int, tuple[float, ...]] | None = None,
) -> DepthProfile:
    if hasattr(backend, "profile_for_depth"):
        return backend.profile_for_depth(depth, head_weights=head_weights)
    return get_depth_profile(depth, head_weights=head_weights)


@dataclass(frozen=True)
class SpotlightRequest:
    lines: list[str]
    queries: list[str]
    depth: Depth = Depth.LOW
    pooling: LinePooling = LinePooling.TOP_K_MEAN
    top_k: int = 3
    subtract_neutral: bool = False
    head_weights: dict[int, tuple[float, ...]] | None = None


@dataclass(frozen=True)
class TokenLineMap:
    token_to_line: list[int | None]
    doc_token_end: int
    num_lines: int


@dataclass(frozen=True)
class SpotlightResponse:
    scores: list[list[float]]
    tokens_read: int
    layers_run: int
    read_layers: list[int]
    latency_ms: float
    backend: str
    model: str


@dataclass(frozen=True)
class Keep:
    """Half-open line span [start_line, end_line) kept verbatim."""

    start_line: int
    end_line: int


@dataclass(frozen=True)
class Fold:
    """Half-open line span [start_line, end_line) folded into a placeholder."""

    start_line: int
    end_line: int
    max_score: float


FoldSegment = Keep | Fold


@dataclass(frozen=True)
class ModelLoadStats:
    loaded_layers: int
    loaded_tensors: int
    loaded_params: int
    skipped_tensors: int
    skipped_visual: int
    skipped_mtp: int
    skipped_upper_layers: int
    skipped_other: int
    loaded_shards: int = 0
    total_shards: int = 0


class AttentionBackend(Protocol):
    backend_name: str
    model_id: str
    loaded_layers: int
    device: str

    def score_prompt(
        self,
        lines: list[str],
        queries: list[str],
        profile: DepthProfile,
        pooling: LinePooling = LinePooling.TOP_K_MEAN,
        top_k: int = 3,
        subtract_neutral: bool = False,
    ) -> SpotlightResponse: ...

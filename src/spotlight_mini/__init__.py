from typing import TYPE_CHECKING, Any

from spotlight_mini.backends import create_backend, select_backend_name
from spotlight_mini.prompt import (
    CUE_HEADER,
    NEUTRAL_QUERY,
    PREFIX_HEADER,
    build_document_prefix,
    build_query_suffix,
    encode_document_prefix,
    encode_query_suffix,
)
from spotlight_mini.scoring import (
    aggregate_attention_to_lines,
    bm25_score_lines,
    build_fold_plan,
    head_tail_score_lines,
    normalize_scores,
    per_head_line_scores,
    recall_at_k,
    render_folded,
    roc_auc,
    softmax_and_mask_prefix,
    top_k_hit,
)
from spotlight_mini.server import SpotlightServer
from spotlight_mini.types import (
    AttentionBackend,
    ContextScalingConfig,
    DEFAULT_MODEL_ID,
    DEPTH_PROFILES,
    Depth,
    DepthProfile,
    Fold,
    FoldSegment,
    Keep,
    LinePooling,
    MODEL_PRESETS,
    ModelArchitecture,
    ModelLoadStats,
    ModelSpec,
    SpotlightRequest,
    SpotlightResponse,
    TokenLineMap,
    build_depth_profiles,
    get_depth_profile,
    parse_model_spec,
    resolve_model_preset,
    select_required_safetensors_files,
)

if TYPE_CHECKING:
    from spotlight_mini.backends.torch_backend import TorchSpotlightBackend


def __getattr__(name: str) -> Any:
    if name == "TorchSpotlightBackend":
        from spotlight_mini.backends.torch_backend import TorchSpotlightBackend

        return TorchSpotlightBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AttentionBackend",
    "CUE_HEADER",
    "ContextScalingConfig",
    "DEFAULT_MODEL_ID",
    "DEPTH_PROFILES",
    "Depth",
    "DepthProfile",
    "Fold",
    "FoldSegment",
    "Keep",
    "LinePooling",
    "MODEL_PRESETS",
    "ModelArchitecture",
    "ModelLoadStats",
    "ModelSpec",
    "NEUTRAL_QUERY",
    "PREFIX_HEADER",
    "SpotlightRequest",
    "SpotlightResponse",
    "SpotlightServer",
    "TokenLineMap",
    "TorchSpotlightBackend",
    "aggregate_attention_to_lines",
    "bm25_score_lines",
    "build_depth_profiles",
    "build_document_prefix",
    "build_fold_plan",
    "build_query_suffix",
    "create_backend",
    "encode_document_prefix",
    "encode_query_suffix",
    "get_depth_profile",
    "head_tail_score_lines",
    "normalize_scores",
    "parse_model_spec",
    "per_head_line_scores",
    "recall_at_k",
    "render_folded",
    "resolve_model_preset",
    "roc_auc",
    "select_backend_name",
    "select_required_safetensors_files",
    "softmax_and_mask_prefix",
    "top_k_hit",
]

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B-Base"


class Depth(str, Enum):
    LOW = "low"
    MED = "med"
    HIGH = "high"
    MAX = "max"


class LinePooling(str, Enum):
    MAX = "max"
    TOP_K_MEAN = "top_k_mean"


@dataclass(frozen=True)
class DepthProfile:
    depth: Depth
    stop_layer: int
    read_layers: tuple[int, ...]
    head_weights: dict[int, tuple[float, ...]] | None = None


DEPTH_PROFILES: dict[Depth, DepthProfile] = {
    Depth.LOW: DepthProfile(depth=Depth.LOW, stop_layer=12, read_layers=(3, 7, 11)),
    Depth.MED: DepthProfile(depth=Depth.MED, stop_layer=16, read_layers=(3, 7, 11, 15)),
    Depth.HIGH: DepthProfile(depth=Depth.HIGH, stop_layer=20, read_layers=(3, 7, 11, 15, 19)),
    Depth.MAX: DepthProfile(depth=Depth.MAX, stop_layer=24, read_layers=(3, 7, 11, 15, 19, 23)),
}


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

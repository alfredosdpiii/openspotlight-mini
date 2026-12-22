from __future__ import annotations

import json
import logging
import platform
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spotlight_mini.types import (
    AttentionBackend,
    DEFAULT_MODEL_ID,
    Depth,
    ModelArchitecture,
    parse_model_spec,
    resolve_model_preset,
)

if TYPE_CHECKING:
    from spotlight_mini.backends.torch_backend import TorchSpotlightBackend


def _mlx_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # type: ignore[import-not-found]
        import mlx_lm  # type: ignore[import-not-found]
    except Exception:
        return False
    return True


_logger = logging.getLogger(__name__)


def _resolve_config_path_for_auto(resolved_model_id: str, local_files_only: bool) -> Path | None:
    model_path = Path(resolved_model_id)
    if model_path.is_dir():
        cfg_path = model_path / "config.json"
        return cfg_path if cfg_path.is_file() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(resolved_model_id, "config.json", local_files_only=local_files_only))
    except (OSError, HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError) as exc:
        _logger.debug("Could not fetch config.json for auto backend routing (%s): %s", resolved_model_id, exc)
        return None


def _load_model_config_for_auto(resolved_model_id: str, local_files_only: bool) -> dict[str, Any] | None:
    cfg_path = _resolve_config_path_for_auto(resolved_model_id, local_files_only=local_files_only)
    if cfg_path is None:
        return None
    try:
        raw = json.loads(cfg_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        _logger.debug("Could not parse config.json for auto backend routing (%s): %s", cfg_path, exc)
        return None
    return raw if isinstance(raw, dict) else None


def select_backend_name(
    requested: str = "auto",
    model_id: str | None = None,
    local_files_only: bool = False,
) -> str:
    """Resolve 'auto' to 'mlx' only for Qwen3.5 on Apple Silicon macOS, otherwise 'torch'."""
    if requested in ("torch", "mlx"):
        return requested
    if requested != "auto":
        raise ValueError(f"Unsupported backend '{requested}'; expected 'auto', 'torch', or 'mlx'")
    if not _mlx_available():
        return "torch"
    if model_id is None:
        return "mlx"
    resolved_model_id, _ = resolve_model_preset(model_id)
    raw_cfg = _load_model_config_for_auto(resolved_model_id, local_files_only=local_files_only)
    if raw_cfg is None:
        return "mlx"
    spec = parse_model_spec(raw_cfg, resolved_model_id)
    return "mlx" if spec.architecture == ModelArchitecture.QWEN3_5_TEXT else "torch"


def create_backend(
    backend: str = "auto",
    model_id: str = DEFAULT_MODEL_ID,
    max_depth: Depth = Depth.MAX,
    **kwargs: Any,
) -> AttentionBackend:
    resolved = select_backend_name(
        backend,
        model_id=model_id,
        local_files_only=bool(kwargs.get("local_files_only", False)),
    )
    if resolved == "mlx":
        from spotlight_mini.backends.mlx_backend import MlxQwen35Backend

        return MlxQwen35Backend(model_id=model_id, max_depth=max_depth, **kwargs)
    from spotlight_mini.backends.torch_backend import TorchSpotlightBackend

    return TorchSpotlightBackend(model_id=model_id, max_depth=max_depth, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "TorchSpotlightBackend":
        from spotlight_mini.backends.torch_backend import TorchSpotlightBackend

        return TorchSpotlightBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["TorchSpotlightBackend", "create_backend", "select_backend_name"]

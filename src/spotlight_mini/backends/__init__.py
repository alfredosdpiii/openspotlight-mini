from __future__ import annotations

import platform
from typing import Any

from spotlight_mini.types import AttentionBackend, DEFAULT_MODEL_ID, Depth


def _mlx_available() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # type: ignore[import-not-found]
        import mlx_lm  # type: ignore[import-not-found]
    except Exception:
        return False
    return True


def select_backend_name(requested: str = "auto") -> str:
    """Resolve 'auto' to 'mlx' on Apple Silicon macOS with mlx installed, otherwise 'torch'."""
    if requested == "auto":
        return "mlx" if _mlx_available() else "torch"
    if requested in ("torch", "mlx"):
        return requested
    raise ValueError(f"Unsupported backend '{requested}'; expected 'auto', 'torch', or 'mlx'")


def create_backend(
    backend: str = "auto",
    model_id: str = DEFAULT_MODEL_ID,
    max_depth: Depth = Depth.MAX,
    **kwargs: Any,
) -> AttentionBackend:
    resolved = select_backend_name(backend)
    if resolved == "mlx":
        from spotlight_mini.backends.mlx_backend import MlxQwen35Backend

        return MlxQwen35Backend(model_id=model_id, max_depth=max_depth, **kwargs)
    from spotlight_mini.backends.torch_backend import TorchQwen35Backend

    return TorchQwen35Backend(model_id=model_id, max_depth=max_depth, **kwargs)


__all__ = ["create_backend", "select_backend_name"]

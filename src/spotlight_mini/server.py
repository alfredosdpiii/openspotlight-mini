from __future__ import annotations

import json
from dataclasses import asdict
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from spotlight_mini.types import (
    AttentionBackend,
    Depth,
    LinePooling,
    resolve_backend_depth_profile,
)


class _SpotlightHandler(BaseHTTPRequestHandler):
    server: SpotlightServer

    def log_message(self, format: str, *args: Any) -> None:
        # Zero data retention: avoid emitting request metadata to stderr by default.
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        backend = self.server.backend
        health: dict[str, Any] = {
            "status": "ok",
            "model": backend.model_id,
            "backend": backend.backend_name,
            "loaded_layers": backend.loaded_layers,
            "device": backend.device,
        }
        arch = getattr(backend, "architecture", None)
        if arch is not None:
            health["architecture"] = arch.value if isinstance(arch, Enum) else str(arch)
        ctx_len = getattr(backend, "context_length", None)
        if ctx_len is not None:
            health["context_length"] = int(ctx_len)
        load_stats = getattr(backend, "load_stats", None)
        if load_stats is not None:
            health["load_stats"] = asdict(load_stats)
        self._send_json(HTTPStatus.OK, health)

    def do_POST(self) -> None:
        if self.path != "/v1/spotlight":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty request body"})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {exc}"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return

        lines = payload.get("lines")
        queries = payload.get("queries")
        if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "`lines` must be a list of strings"})
            return
        if not isinstance(queries, list) or not queries or not all(isinstance(x, str) for x in queries):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "`queries` must be a non-empty list of strings"})
            return

        try:
            depth = Depth(payload.get("depth", Depth.LOW.value))
            pooling = LinePooling(payload.get("pooling", LinePooling.TOP_K_MEAN.value))
            top_k = int(payload.get("top_k", 3))
            if top_k < 1:
                raise ValueError("top_k must be >= 1")
            subtract_neutral = bool(payload.get("subtract_neutral", False))
            raw_hw = payload.get("head_weights")
            head_weights = None
            if raw_hw is not None:
                head_weights = {int(k): tuple(float(w) for w in v) for k, v in raw_hw.items()}
            profile = resolve_backend_depth_profile(
                self.server.backend, depth, head_weights=head_weights
            )
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if profile.stop_layer > self.server.backend.loaded_layers:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": (
                        f"requested depth '{depth.value}' needs {profile.stop_layer} layers, "
                        f"server loaded {self.server.backend.loaded_layers}"
                    )
                },
            )
            return

        try:
            resp = self.server.backend.score_prompt(
                lines=lines,
                queries=queries,
                profile=profile,
                pooling=pooling,
                top_k=top_k,
                subtract_neutral=subtract_neutral,
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, asdict(resp))


class SpotlightServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], backend: AttentionBackend) -> None:
        self.backend = backend
        super().__init__(server_address, _SpotlightHandler)

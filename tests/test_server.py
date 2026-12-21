from __future__ import annotations

import json
import threading
import urllib.request
import urllib.error

from spotlight_mini.server import SpotlightServer
from spotlight_mini.types import (
    DEPTH_PROFILES,
    Depth,
    DepthProfile,
    LinePooling,
    SpotlightResponse,
)
from spotlight_mini.scoring import bm25_score_lines


class StubBackend:
    backend_name = "stub"
    model_id = "Qwen/Qwen3.5-2B-Base"
    loaded_layers = 12
    device = "cpu"

    def score_prompt(
        self,
        lines: list[str],
        queries: list[str],
        profile: DepthProfile,
        pooling: LinePooling = LinePooling.TOP_K_MEAN,
        top_k: int = 3,
        subtract_neutral: bool = False,
    ) -> SpotlightResponse:
        scores = [bm25_score_lines(lines, q) for q in queries]
        return SpotlightResponse(
            scores=scores,
            tokens_read=sum(len(l.split()) for l in lines) + 10,
            layers_run=profile.stop_layer,
            read_layers=list(profile.read_layers),
            latency_ms=1.5,
            backend=self.backend_name,
            model=self.model_id,
        )


def test_server_health_and_spotlight_endpoints() -> None:
    server = SpotlightServer(("127.0.0.1", 0), backend=StubBackend())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode())
            assert health["status"] == "ok"
            assert health["backend"] == "stub"
            assert health["loaded_layers"] == 12
            assert health["model"] == "Qwen/Qwen3.5-2B-Base"

        payload = json.dumps({
            "lines": ["first line", "bug in auth token parser", "last line"],
            "queries": ["auth token parser", "first line"],
            "depth": "low",
            "pooling": "top_k_mean",
            "top_k": 3,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/spotlight",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode())
            assert len(body["scores"]) == 2
            assert len(body["scores"][0]) == 3
            assert body["scores"][0][1] == 1.0
            assert body["scores"][1][0] == 1.0
            assert body["layers_run"] == 12
            assert body["read_layers"] == [3, 7, 11]

        # Invalid depth returns 400
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/spotlight",
            data=json.dumps({"lines": ["a"], "queries": ["a"], "depth": "ultra"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTP 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

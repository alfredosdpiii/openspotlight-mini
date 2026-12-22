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


def test_server_health_metadata_and_dynamic_depth_profiles() -> None:
    from spotlight_mini.types import ModelArchitecture, ModelLoadStats, build_depth_profiles

    class RichBackend(StubBackend):
        model_id = "Qwen/Qwen2.5-7B-Instruct-1M"
        architecture = ModelArchitecture.QWEN2
        context_length = 1_010_000
        loaded_layers = 14
        depth_profiles = build_depth_profiles(28)
        load_stats = ModelLoadStats(14, 10, 1000, 5, 0, 0, 4, 1, loaded_shards=2, total_shards=4)

        def profile_for_depth(self, depth: Depth | str, head_weights=None) -> DepthProfile:
            parsed = depth if isinstance(depth, Depth) else Depth(depth)
            base = self.depth_profiles[parsed]
            if head_weights is None:
                return base
            return DepthProfile(base.depth, base.stop_layer, base.read_layers, head_weights=head_weights)

    server = SpotlightServer(("127.0.0.1", 0), backend=RichBackend())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode())
            assert health["architecture"] == "qwen2"
            assert health["context_length"] == 1_010_000
            assert health["load_stats"]["loaded_shards"] == 2
            assert health["load_stats"]["total_shards"] == 4

        payload = json.dumps({
            "lines": ["first", "second target", "third"],
            "queries": ["second target"],
            "depth": "low",
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/spotlight",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read().decode())
            assert body["layers_run"] == 14
            assert body["read_layers"][-1] == 13
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_server_spotlight_returns_400_on_backend_value_error() -> None:
    class OverflowBackend(StubBackend):
        def score_prompt(
            self,
            lines: list[str],
            queries: list[str],
            profile: DepthProfile,
            pooling: LinePooling = LinePooling.TOP_K_MEAN,
            top_k: int = 3,
            subtract_neutral: bool = False,
        ) -> SpotlightResponse:
            raise ValueError(
                "Prompt requires 300000 tokens, exceeding effective context_length=262144. "
                "Pass --context-length 1048576 to enable YaRN scaling."
            )

    server = SpotlightServer(("127.0.0.1", 0), backend=OverflowBackend())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        payload = json.dumps({
            "lines": ["alpha", "beta"],
            "queries": ["alpha"],
            "depth": "low",
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/spotlight",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
            raise AssertionError("expected HTTP 400 on backend ValueError")
        except urllib.error.HTTPError as err:
            assert err.code == 400
            body = json.loads(err.read().decode())
            assert "--context-length" in body["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from spotlight_mini import cli
from spotlight_mini.scoring import bm25_score_lines
from spotlight_mini.types import DepthProfile, LinePooling, ModelLoadStats, SpotlightResponse


class _StubCliBackend:
    backend_name = "stub"
    model_id = "Qwen/Qwen3.5-2B-Base"
    loaded_layers = 24
    device = "cpu"
    load_stats = ModelLoadStats(
        loaded_layers=24,
        loaded_tensors=10,
        loaded_params=1000,
        skipped_tensors=5,
        skipped_visual=3,
        skipped_mtp=1,
        skipped_upper_layers=0,
        skipped_other=1,
    )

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
            tokens_read=sum(len(l.split()) for l in lines) + 8,
            layers_run=profile.stop_layer,
            read_layers=list(profile.read_layers),
            latency_ms=1.0,
            backend=self.backend_name,
            model=self.model_id,
        )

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
    ) -> tuple[SpotlightResponse, list[np.ndarray] | None]:
        resp = self.score_prompt(lines, queries, profile, pooling, top_k, subtract_neutral)
        per_head = None
        if include_per_head:
            per_head = [
                np.tile(np.array(s, dtype=np.float32), (len(profile.read_layers), 2, 1))
                for s in resp.scores
            ]
        return resp, per_head


def test_cli_spot_json_and_text(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "create_backend", lambda **_kw: _StubCliBackend())
    sample = tmp_path / "sample.py"
    sample.write_text("import os\ndef check_signature(a, b):\n    return a == b\n")

    rc = cli.main(["spot", "--query", "check signature", "--json", str(sample)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "stub"
    assert len(payload["scores"][0]) == 3
    assert payload["scores"][0][1] == 1.0

    rc2 = cli.main(["spot", "--query", "check signature", "--limit", "2", str(sample)])
    assert rc2 == 0
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 2
    assert "check_signature" in out_lines[0]


def test_cli_fold_from_stdin(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "create_backend", lambda **_kw: _StubCliBackend())
    stdin_lines = [f"boring filler line number {i} with extra padding text" for i in range(20)]
    stdin_lines[10] = "CRITICAL: database deadlock detected in worker pool"
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(stdin_lines)))

    rc = cli.main(["fold", "--query", "database deadlock", "--max-tokens", "40", "--halo", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CRITICAL: database deadlock detected in worker pool" in out
    assert "... [folded lines " in out


def test_cli_bench_writes_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    monkeypatch.setattr("spotlight_mini.bench.create_backend", lambda **_kw: _StubCliBackend())
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "category": "python_code",
                    "semantic": True,
                    "query": "alpha beta",
                    "lines": ["noise one", "alpha beta target", "noise two", "noise three"],
                    "target_lines": [1],
                },
                {
                    "id": "c2",
                    "category": "test_log",
                    "semantic": False,
                    "query": "failed test",
                    "lines": ["ok 1", "ok 2", "failed test boom", "ok 3"],
                    "target_lines": [2],
                },
            ]
        )
    )
    out_json = tmp_path / "report.json"
    rc = cli.main(["bench", "--cases", str(cases_file), "--depths", "low", "--out", str(out_json)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "bm25" in stdout
    assert "low:raw" in stdout
    report = json.loads(out_json.read_text())
    assert report["num_cases"] == 2
    assert "low" in report["depths"]


def test_cli_context_length_prefill_chunk_and_preset_passthrough(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from spotlight_mini.types import Depth, ModelArchitecture, build_depth_profiles

    seen_kwargs: list[dict] = []

    class _RichStub(_StubCliBackend):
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

    def fake_create(**kwargs):
        seen_kwargs.append(kwargs)
        return _RichStub()

    monkeypatch.setattr(cli, "create_backend", fake_create)
    monkeypatch.setattr("spotlight_mini.bench.create_backend", fake_create)

    sample = tmp_path / "sample.py"
    sample.write_text("import os\ndef find_me(): return 42\n")
    rc = cli.main(
        [
            "spot",
            "--model",
            "qwen2.5-7b-1m",
            "--context-length",
            "1010000",
            "--prefill-chunk-size",
            "2048",
            "--query",
            "find_me",
            "--json",
            str(sample),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["layers_run"] == 14
    assert seen_kwargs[-1]["model_id"] == "qwen2.5-7b-1m"
    assert seen_kwargs[-1]["context_length"] == 1_010_000
    assert seen_kwargs[-1]["prefill_chunk_size"] == 2048

    cases_file = tmp_path / "cases.json"
    cases_file.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "category": "python_code",
                    "semantic": True,
                    "query": "alpha",
                    "lines": ["noise", "alpha target", "noise"],
                    "target_lines": [1],
                },
                {
                    "id": "c2",
                    "category": "test_log",
                    "semantic": False,
                    "query": "boom",
                    "lines": ["ok", "boom fail", "ok"],
                    "target_lines": [1],
                },
            ]
        )
    )
    out_json = tmp_path / "bench.json"
    rc_b = cli.main(
        [
            "bench",
            "--model",
            "qwen2.5-7b-1m",
            "--context-length",
            "1010000",
            "--prefill-chunk-size",
            "2048",
            "--cases",
            str(cases_file),
            "--depths",
            "low",
            "--out",
            str(out_json),
        ]
    )
    assert rc_b == 0
    capsys.readouterr()
    report = json.loads(out_json.read_text())
    assert report["architecture"] == "qwen2"
    assert report["context_length"] == 1_010_000
    assert report["load_stats"]["loaded_shards"] == 2
    assert report["load_stats"]["total_shards"] == 4
    assert report["depths"]["low"]["stop_layer"] == 14

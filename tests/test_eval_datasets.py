from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from build_eval_datasets import (
    build_mrcr_case,
    build_qasper_case,
    build_repobench_case,
    build_swebench_case,
    parse_unified_diff_file_targets,
)


def test_parse_unified_diff_modifications_deletions_additions_multifile() -> None:
    patch = """diff --git a/pkg/alpha.py b/pkg/alpha.py
--- a/pkg/alpha.py
+++ b/pkg/alpha.py
@@ -5,4 +5,4 @@ def foo():
     keep_one = 1
-    old_val = 2
-    old_val2 = 3
+    new_val = 20
     keep_two = 4
@@ -20,2 +19,4 @@ def bar():
     ctx = True
+    added_a = 1
+    added_b = 2
     ctx_end = False
diff --git a/pkg/new_file.py b/pkg/new_file.py
--- /dev/null
+++ b/pkg/new_file.py
@@ -0,0 +1,2 @@
+def created():
+    return 1
diff --git a/pkg/beta.py b/pkg/beta.py
--- a/pkg/beta.py
+++ b/pkg/beta.py
@@ -10,3 +10,2 @@ def baz():
     a = 1
-    deleted = 2
     b = 3
"""
    targets = parse_unified_diff_file_targets(patch)
    assert targets == {
        "pkg/alpha.py": [5, 6, 20],
        "pkg/beta.py": [10],
    }, f"unexpected parsed diff targets: {targets}"


def test_build_swebench_case_valid_and_rejections() -> None:
    file_text = "\n".join(f"line_{i} = {i}" for i in range(30))
    row = {
        "instance_id": "repo__proj-123",
        "repo": "org/proj",
        "base_commit": "abcdef123456",
        "problem_statement": "x" * 1500,
    }
    case = build_swebench_case(row, file_text, "src/mod.py", [4, 5, 30], max_chars=2000)
    assert case is not None
    assert case["id"] == "swe_bench_verified__repo__proj-123"
    assert case["category"] == "swe_bench_verified"
    assert case["semantic"] is True
    assert len(case["query"]) == 1200, "query must be trimmed to <= 1200 chars"
    assert case["target_lines"] == [4, 5, 29], "EOF anchor should clamp to last line"
    assert case["metadata"]["file_path"] == "src/mod.py"

    short_text = "\n".join(f"line_{i}" for i in range(10))
    assert build_swebench_case(row, short_text, "src/mod.py", [2]) is None
    assert build_swebench_case(row, file_text, "src/mod.py", [2], max_chars=50) is None
    assert build_swebench_case(row, file_text, "src/mod.py", []) is None
    assert build_swebench_case(row, file_text, "src/mod.py", list(range(30))) is None


def test_build_mrcr_case_desired_index_and_fallback() -> None:
    msgs = [
        {"role": "user", "content": "Follow the conversation carefully."},
        {"role": "user", "content": "write a poem about clocks"},
        {"role": "assistant", "content": "Tick tock line 1\nTick tock line 2\nTick tock line 3"},
        {"role": "user", "content": "write a poem about rivers"},
        {"role": "assistant", "content": "River flows line 1\nRiver flows line 2\nRiver flows line 3"},
        {"role": "user", "content": "write a poem about clocks"},
        {"role": "assistant", "content": "Second clock line 1\nSecond clock line 2\nSecond clock line 3"},
        {
            "role": "user",
            "content": (
                "Prepend Z9xQ1aB2c3 to the 2nd (1 indexed) poem about clocks. "
                "Do not include any other text in your response."
            ),
        },
    ]
    row = {
        "prompt": json.dumps(msgs),
        "answer": "Z9xQ1aB2c3Second clock line 1\nSecond clock line 2\nSecond clock line 3",
        "random_string_to_prepend": "Z9xQ1aB2c3",
        "n_needles": 2,
        "desired_msg_index": 5,
    }
    case = build_mrcr_case(row, max_chars=5000, source_id="test_mrcr_0")
    assert case is not None
    assert case["id"] == "openai_mrcr__test_mrcr_0"
    assert case["category"] == "openai_mrcr"
    assert "Z9xQ1aB2c3" not in case["query"], "random prepend string must be stripped from query"
    assert case["query"] == "Return the 2nd (1 indexed) poem about clocks.", (
        f"expected cleaned MRCR query, got: {case['query']!r}"
    )
    target_text = "\n".join(case["lines"][i] for i in case["target_lines"])
    assert "Assistant: Second clock line 1" in target_text
    assert "Second clock line 3" in target_text

    row_no_idx = dict(row)
    row_no_idx.pop("desired_msg_index")
    case_fallback = build_mrcr_case(row_no_idx, max_chars=5000, source_id="test_mrcr_fb")
    assert case_fallback is not None
    assert case_fallback["target_lines"] == case["target_lines"]

    assert build_mrcr_case(row, max_chars=50) is None


def test_build_repobench_case_valid_and_no_next_line_leak() -> None:
    row = {
        "repo_name": "org/repo",
        "file_path": "pkg/use.py",
        "context": [
            {
                "path": "pkg/a.py",
                "identifier": "Alpha",
                "snippet": "class Alpha:\n    def f(self):\n        return 1\n    def g(self):\n        return 2",
            },
            {
                "path": "pkg/b.py",
                "identifier": "Beta",
                "snippet": "class Beta:\n    def run(self, x):\n        return x * 2\n    def stop(self):\n        return 0",
            },
            {
                "path": "pkg/c.py",
                "identifier": "Gamma",
                "snippet": "class Gamma:\n    def h(self):\n        return 3\n    def i(self):\n        return 4",
            },
            {
                "path": "pkg/d.py",
                "identifier": "Delta",
                "snippet": "class Delta:\n    def j(self):\n        return 5\n    def k(self):\n        return 6",
            },
        ],
        "gold_snippet_index": 1,
        "import_statement": "from pkg.b import Beta",
        "cropped_code": "\n".join(f"stmt_{i} = {i}" for i in range(25)),
        "next_line": "SECRET_NEXT_LINE = Beta().run(42)",
        "level": "2k",
    }
    case = build_repobench_case(row, max_chars=4000, source_id="rb_0")
    assert case is not None
    assert case["id"] == "repobench_r__rb_0"
    assert case["category"] == "repobench_r"
    assert "SECRET_NEXT_LINE" not in case["query"], "next_line must never leak into query"
    assert "from pkg.b import Beta" in case["query"]
    assert "stmt_24 = 24" in case["query"]
    assert "stmt_0 = 0" not in case["query"], "only last 15 lines of cropped_code should be included"
    target_lines_text = [case["lines"][i] for i in case["target_lines"]]
    assert target_lines_text[0] == "# file: pkg/b.py | symbol: Beta"
    assert any("def run(self, x):" in ln for ln in target_lines_text)

    two_snippet_row = dict(row, context=row["context"][:2])
    assert build_repobench_case(two_snippet_row) is None, "2-snippet rows must be rejected by default"

    skewed_context = list(row["context"])
    skewed_context[1] = {
        "path": "pkg/b.py",
        "identifier": "Beta",
        "snippet": "\n".join(f"    line_{i} = {i}" for i in range(30)),
    }
    skewed_row = dict(row, context=skewed_context)
    assert build_repobench_case(skewed_row) is None, ">40% target-fraction rows must be rejected"

    bad_row = dict(row, gold_snippet_index=5)
    assert build_repobench_case(bad_row) is None
    assert build_repobench_case(row, max_chars=40) is None


def test_build_qasper_case_alignment_and_unanswerable_skip() -> None:
    paper = {
        "title": "Fast Sparse Attention",
        "abstract": "We propose sparse attention for long documents.",
        "full_text": [
            {
                "section_name": "Introduction",
                "paragraphs": [f"Intro paragraph {i} with background context." for i in range(5)],
            },
            {
                "section_name": "Experiments",
                "paragraphs": [
                    "We evaluate on WikiText-103 and PG-19 benchmarks.",
                    "Our method achieves 14.2 perplexity with 3x speedup.",
                    "Ablations show block size 64 works best.",
                    "Training takes 12 hours on 8 GPUs.",
                ],
            },
        ],
    }
    qa_valid = {
        "question_id": "q1",
        "question": "Which benchmarks are evaluated?",
        "answers": [
            {
                "answer": {
                    "unanswerable": False,
                    "evidence": ["  We evaluate on   WikiText-103 and PG-19 benchmarks. "],
                }
            }
        ],
    }
    case = build_qasper_case(paper, qa_valid, max_chars=5000, paper_id="2101.00001")
    assert case is not None
    assert case["id"] == "qasper__2101.00001__q1"
    assert case["category"] == "qasper"
    assert len(case["target_lines"]) == 1
    assert "WikiText-103 and PG-19" in case["lines"][case["target_lines"][0]]

    qa_unanswerable = {
        "question_id": "q2",
        "question": "What license is used?",
        "answers": [{"answer": {"unanswerable": True, "evidence": ["We evaluate on WikiText-103."]}}],
    }
    assert build_qasper_case(paper, qa_unanswerable, paper_id="2101.00001") is None

    qa_unaligned = {
        "question_id": "q3",
        "question": "What optimizer?",
        "answers": [{"answer": {"unanswerable": False, "evidence": ["Nonexistent sentence."]}}],
    }
    assert build_qasper_case(paper, qa_unaligned, paper_id="2101.00001") is None
    assert build_qasper_case(paper, qa_valid, max_chars=100, paper_id="2101.00001") is None

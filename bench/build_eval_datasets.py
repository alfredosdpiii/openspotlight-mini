from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence


DEFAULT_CACHE_DIR = Path.home() / ".cache" / "openspotlight-eval"
ALL_DATASETS = ("swe_bench", "mrcr", "repobench", "qasper")
QASPER_TGZ_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_PREPEND_RE = re.compile(r"^Prepend\s+\S+\s+to\s+", re.IGNORECASE)
_MRCR_TRAILING_BOILERPLATE_RE = re.compile(
    r"\s*Do not include any other text in your response\.\s*$", re.IGNORECASE
)
_WS_RE = re.compile(r"\s+")
_SECTION_PREFIX_RE = re.compile(r"^(?:Title:\s*|Abstract:\s*|\[[^\]]+\]\s*)")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def parse_unified_diff_file_targets(patch: str) -> dict[str, list[int]]:
    """Return sorted 0-indexed old-file line numbers modified or anchored per file."""
    targets: dict[str, set[int]] = {}
    current_file: str | None = None
    in_hunk = False
    old_line = 0
    hunk_removed: list[int] = []
    hunk_add_anchor: int | None = None

    def flush_hunk() -> None:
        nonlocal in_hunk, hunk_removed, hunk_add_anchor
        if current_file and in_hunk:
            if hunk_removed:
                targets.setdefault(current_file, set()).update(hunk_removed)
            elif hunk_add_anchor is not None:
                targets.setdefault(current_file, set()).add(max(0, hunk_add_anchor))
        in_hunk = False
        hunk_removed = []
        hunk_add_anchor = None

    for raw in patch.splitlines():
        if raw.startswith("diff --git "):
            flush_hunk()
            current_file = None
            continue
        if raw.startswith("--- "):
            flush_hunk()
            path_part = raw[4:].split("\t", 1)[0].strip()
            if path_part == "/dev/null":
                current_file = None
            elif path_part.startswith("a/"):
                current_file = path_part[2:]
            else:
                current_file = path_part
            continue
        if raw.startswith("+++ "):
            continue

        m = _HUNK_HEADER_RE.match(raw)
        if m:
            flush_hunk()
            old_start = int(m.group(1))
            old_line = max(0, old_start - 1)
            in_hunk = True
            continue

        if not in_hunk or current_file is None:
            continue
        if raw.startswith("\\"):
            continue
        if raw.startswith("-"):
            hunk_removed.append(old_line)
            old_line += 1
        elif raw.startswith("+"):
            if hunk_add_anchor is None:
                hunk_add_anchor = old_line
        elif raw.startswith(" ") or raw == "":
            old_line += 1

    flush_hunk()
    return {path: sorted(idxs) for path, idxs in targets.items() if idxs}


def build_swebench_case(
    row: dict[str, Any],
    file_text: str,
    file_path: str,
    target_lines: Sequence[int],
    *,
    max_chars: int = 8000,
) -> dict[str, Any] | None:
    lines = file_text.splitlines()
    if len(lines) < 20:
        return None

    approx_chars = sum(len(line) for line in lines)
    if approx_chars > max_chars:
        return None

    valid_targets = sorted(
        {
            min(idx, len(lines) - 1)
            for idx in target_lines
            if 0 <= idx <= len(lines)
        }
    )
    if not valid_targets or len(valid_targets) >= len(lines):
        return None

    query = (row.get("problem_statement") or "").strip()[:1200].rstrip()
    if not query:
        return None

    instance_id = str(row.get("instance_id") or "")
    return {
        "id": f"swe_bench_verified__{instance_id}",
        "category": "swe_bench_verified",
        "semantic": True,
        "query": query,
        "lines": lines,
        "target_lines": valid_targets,
        "metadata": {
            "dataset": "princeton-nlp/SWE-bench_Verified",
            "source_id": instance_id,
            "approx_chars": approx_chars,
            "repo": row.get("repo", ""),
            "base_commit": row.get("base_commit", ""),
            "file_path": file_path,
        },
    }


def _strip_mrcr_prepend(query: str, random_prefix: str) -> str:
    cleaned: str | None = None
    if random_prefix:
        exact = f"Prepend {random_prefix} to "
        if query.startswith(exact):
            cleaned = query[len(exact) :].strip()
    if cleaned is None:
        cleaned = _PREPEND_RE.sub("", query, count=1).strip()
    cleaned = _MRCR_TRAILING_BOILERPLATE_RE.sub("", cleaned).strip()
    if cleaned.startswith("the "):
        cleaned = f"Return {cleaned}"
    return cleaned


def build_mrcr_case(
    row: dict[str, Any],
    *,
    max_chars: int = 24000,
    source_id: str | None = None,
) -> dict[str, Any] | None:
    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, str):
        try:
            msgs = json.loads(raw_prompt)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_prompt, list):
        msgs = raw_prompt
    else:
        return None

    if not isinstance(msgs, list) or len(msgs) < 3:
        return None
    if msgs[-1].get("role") != "user":
        return None

    doc_msgs = msgs[:-1]
    random_prefix = str(row.get("random_string_to_prepend") or "")
    raw_query = str(msgs[-1].get("content") or "").strip()
    query = _strip_mrcr_prepend(raw_query, random_prefix)
    if not query:
        return None

    raw_answer = str(row.get("answer") or "")
    if random_prefix and raw_answer.startswith(random_prefix):
        stripped_answer = raw_answer[len(random_prefix) :]
    else:
        stripped_answer = raw_answer
    stripped_norm = stripped_answer.strip()

    target_msg_idx: int | None = None
    di = row.get("desired_msg_index")
    if isinstance(di, int):
        # In openai/mrcr parquet shards, desired_msg_index points to the user prompt
        # whose immediately following assistant turn contains the needle.
        if (
            0 <= di < len(doc_msgs)
            and doc_msgs[di].get("role") == "assistant"
            and (not stripped_norm or str(doc_msgs[di].get("content") or "").strip() == stripped_norm)
        ):
            target_msg_idx = di
        elif (
            0 <= di + 1 < len(doc_msgs)
            and doc_msgs[di + 1].get("role") == "assistant"
            and (not stripped_norm or str(doc_msgs[di + 1].get("content") or "").strip() == stripped_norm)
        ):
            target_msg_idx = di + 1

    if target_msg_idx is None and stripped_norm:
        for idx, msg in enumerate(doc_msgs):
            if msg.get("role") == "assistant" and str(msg.get("content") or "").strip() == stripped_norm:
                target_msg_idx = idx
                break

    if target_msg_idx is None:
        return None

    lines: list[str] = []
    target_lines: list[int] = []
    for idx, msg in enumerate(doc_msgs):
        role = str(msg.get("role") or "")
        label = "User:" if role == "user" else "Assistant:"
        content_lines = [ln for ln in str(msg.get("content") or "").splitlines() if ln.strip()]
        if not content_lines:
            continue
        start = len(lines)
        lines.append(f"{label} {content_lines[0]}")
        lines.extend(content_lines[1:])
        if idx == target_msg_idx:
            target_lines = list(range(start, len(lines)))

    if len(lines) < 10 or not target_lines or len(target_lines) >= len(lines):
        return None

    approx_chars = sum(len(line) for line in lines)
    if approx_chars > max_chars:
        return None

    sid = source_id or hashlib.sha1(raw_query.encode("utf-8")).hexdigest()[:12]
    return {
        "id": f"openai_mrcr__{sid}",
        "category": "openai_mrcr",
        "semantic": True,
        "query": query,
        "lines": lines,
        "target_lines": target_lines,
        "metadata": {
            "dataset": "openai/mrcr",
            "source_id": sid,
            "approx_chars": approx_chars,
            "n_needles": row.get("n_needles"),
            "desired_msg_index": di,
            "target_msg_index": target_msg_idx,
        },
    }


def build_repobench_case(
    row: dict[str, Any],
    *,
    max_chars: int = 8000,
    min_snippets: int = 4,
    max_target_fraction: float = 0.40,
    source_id: str | None = None,
) -> dict[str, Any] | None:
    context = row.get("context")
    gold_idx = row.get("gold_snippet_index")
    if not isinstance(context, list) or len(context) < min_snippets:
        return None
    if not isinstance(gold_idx, int) or not (0 <= gold_idx < len(context)):
        return None

    lines: list[str] = []
    target_lines: list[int] = []
    for idx, item in enumerate(context):
        if not isinstance(item, dict):
            return None
        path = str(item.get("path") or "")
        ident = str(item.get("identifier") or "")
        snippet = str(item.get("snippet") or "")
        start = len(lines)
        lines.append(f"# file: {path} | symbol: {ident}")
        lines.extend(snippet.splitlines())
        if idx == gold_idx:
            target_lines = list(range(start, len(lines)))

    if (
        len(lines) < 10
        or not target_lines
        or len(target_lines) >= len(lines)
        or (len(target_lines) / len(lines)) > max_target_fraction
    ):
        return None

    approx_chars = sum(len(line) for line in lines)
    if approx_chars > max_chars:
        return None

    imp = str(row.get("import_statement") or "").strip()
    cropped_lines = str(row.get("cropped_code") or "").splitlines()
    tail = "\n".join(cropped_lines[-15:]).strip()
    query = f"{imp}\n\n{tail}".strip() if imp and tail else (imp or tail)
    if not query:
        return None

    sid = source_id or hashlib.sha1(
        f"{row.get('repo_name', '')}:{row.get('file_path', '')}:{tail}".encode("utf-8")
    ).hexdigest()[:12]
    return {
        "id": f"repobench_r__{sid}",
        "category": "repobench_r",
        "semantic": True,
        "query": query,
        "lines": lines,
        "target_lines": target_lines,
        "metadata": {
            "dataset": "tianyang/repobench_python_v1.1",
            "source_id": sid,
            "approx_chars": approx_chars,
            "repo_name": row.get("repo_name", ""),
            "file_path": row.get("file_path", ""),
            "gold_snippet_index": gold_idx,
            "level": row.get("level", ""),
        },
    }


def build_qasper_case(
    paper: dict[str, Any],
    qa: dict[str, Any],
    *,
    max_chars: int = 8000,
    paper_id: str = "",
    split: str = "dev",
) -> dict[str, Any] | None:
    query = str(qa.get("question") or "").strip()
    if not query:
        return None

    lines: list[str] = []
    title = str(paper.get("title") or "").strip()
    abstract = str(paper.get("abstract") or "").strip()
    if title:
        lines.append(f"Title: {title}")
    if abstract:
        lines.append(f"Abstract: {abstract}")

    for sec in paper.get("full_text") or []:
        sname = str(sec.get("section_name") or "Section").strip() or "Section"
        for para in sec.get("paragraphs") or []:
            p = str(para or "").strip()
            if p:
                lines.append(f"[{sname}] {p}")

    if len(lines) < 10:
        return None

    approx_chars = sum(len(line) for line in lines)
    if approx_chars > max_chars:
        return None

    evidences: list[str] = []
    for entry in qa.get("answers") or []:
        ans = entry.get("answer") if isinstance(entry, dict) else None
        if not isinstance(ans, dict) or ans.get("unanswerable"):
            continue
        for ev in ans.get("evidence") or []:
            ev_str = str(ev or "").strip()
            if ev_str and not ev_str.startswith("FLOAT SELECTED:"):
                evidences.append(ev_str)

    if not evidences:
        return None

    norm_lines = [_norm_ws(_SECTION_PREFIX_RE.sub("", line, count=1)) for line in lines]
    matched: set[int] = set()
    for ev in evidences:
        norm_ev = _norm_ws(ev)
        if not norm_ev:
            continue
        for idx, norm_body in enumerate(norm_lines):
            if not norm_body:
                continue
            if norm_ev == norm_body or norm_ev in norm_body or (len(norm_body) >= 30 and norm_body in norm_ev):
                matched.add(idx)

    target_lines = sorted(matched)
    if not target_lines or len(target_lines) >= len(lines):
        return None

    qid = str(qa.get("question_id") or hashlib.sha1(query.encode("utf-8")).hexdigest()[:12])
    pid = paper_id or hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]
    return {
        "id": f"qasper__{pid}__{qid}",
        "category": "qasper",
        "semantic": True,
        "query": query,
        "lines": lines,
        "target_lines": target_lines,
        "metadata": {
            "dataset": "allenai/qasper",
            "source_id": f"{pid}:{qid}",
            "paper_id": pid,
            "question_id": qid,
            "split": split,
            "approx_chars": approx_chars,
        },
    }


def _fetch_swebench_file(repo: str, base_commit: str, file_path: str, cache_dir: Path) -> str | None:
    swe_cache = cache_dir / "swebench"
    swe_cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{repo}:{base_commit}:{file_path}".encode("utf-8")).hexdigest()
    cached = swe_cache / f"{key}.txt"
    if cached.exists():
        return cached.read_text(encoding="utf-8", errors="replace")

    url = f"https://raw.githubusercontent.com/{repo}/{base_commit}/{file_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "openspotlight-eval/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    cached.write_text(text, encoding="utf-8")
    return text


def _load_swebench_cases(
    *,
    limit: int,
    max_chars: int,
    seed: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        repo_id="princeton-nlp/SWE-bench_Verified",
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset",
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(parquet_path)
    indices = list(range(table.num_rows))
    rng = random.Random(seed)
    rng.shuffle(indices)

    candidates: list[dict[str, Any]] = []
    # Fetch enough valid candidates to sample deterministically without fetching all 500 repos.
    pool_target = max(limit * 2, limit + 5)
    for idx in indices:
        if len(candidates) >= pool_target:
            break
        row = {col: table[col][idx].as_py() for col in table.column_names}
        file_targets = parse_unified_diff_file_targets(str(row.get("patch") or ""))
        if not file_targets:
            continue
        for file_path, target_lines in file_targets.items():
            file_text = _fetch_swebench_file(
                str(row["repo"]),
                str(row["base_commit"]),
                file_path,
                cache_dir,
            )
            if file_text is None:
                continue
            case = build_swebench_case(row, file_text, file_path, target_lines, max_chars=max_chars)
            if case is not None:
                candidates.append(case)
                break

    if len(candidates) <= limit:
        return candidates
    return random.Random(seed).sample(candidates, limit)


def _load_mrcr_cases(
    *,
    limit: int,
    max_chars: int,
    seed: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    candidates: list[dict[str, Any]] = []
    # 2needle_1.parquet contains the shortest bins (15k-24k chars); 2needle_0.parquet holds longer contexts.
    shards = ["2needle/2needle_1.parquet", "2needle/2needle_0.parquet"]
    for shard in shards:
        parquet_path = hf_hub_download(
            repo_id="openai/mrcr",
            filename=shard,
            repo_type="dataset",
            cache_dir=str(cache_dir / "hf"),
        )
        table = pq.read_table(parquet_path)
        n_chars_col = table["n_chars"].to_pylist() if "n_chars" in table.column_names else None
        for idx in range(table.num_rows):
            if n_chars_col is not None and n_chars_col[idx] is not None and n_chars_col[idx] > max_chars + 4096:
                continue
            row = {col: table[col][idx].as_py() for col in table.column_names}
            shard_tag = Path(shard).stem
            case = build_mrcr_case(row, max_chars=max_chars, source_id=f"{shard_tag}_row{idx}")
            if case is not None:
                candidates.append(case)
        if len(candidates) >= limit:
            break

    if len(candidates) <= limit:
        return candidates
    return random.Random(seed).sample(candidates, limit)


def _load_repobench_cases(
    *,
    limit: int,
    max_chars: int,
    seed: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        repo_id="tianyang/repobench_python_v1.1",
        filename="data/cross_file_first-00000-of-00002-baebda7f3a6e980a.parquet",
        repo_type="dataset",
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(parquet_path)
    candidates: list[dict[str, Any]] = []
    for idx in range(table.num_rows):
        row = {col: table[col][idx].as_py() for col in table.column_names}
        case = build_repobench_case(row, max_chars=max_chars, source_id=f"cf0_row{idx}")
        if case is not None:
            candidates.append(case)

    if len(candidates) <= limit:
        return candidates
    return random.Random(seed).sample(candidates, limit)


def _ensure_qasper_files(cache_dir: Path) -> tuple[Path, Path]:
    q_dir = cache_dir / "qasper"
    q_dir.mkdir(parents=True, exist_ok=True)
    dev_json = q_dir / "qasper-dev-v0.3.json"
    train_json = q_dir / "qasper-train-v0.3.json"
    if not dev_json.exists() or not train_json.exists():
        tgz = q_dir / "qasper-train-dev-v0.3.tgz"
        if not tgz.exists():
            urllib.request.urlretrieve(QASPER_TGZ_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("qasper-dev-v0.3.json") and not dev_json.exists():
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        dev_json.write_bytes(extracted.read())
                elif member.name.endswith("qasper-train-v0.3.json") and not train_json.exists():
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        train_json.write_bytes(extracted.read())
    return dev_json, train_json


def _load_qasper_cases(
    *,
    limit: int,
    max_chars: int,
    seed: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    dev_json, train_json = _ensure_qasper_files(cache_dir)

    def collect_from_split(path: Path, split: str) -> list[dict[str, Any]]:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for pid, paper in data.items():
            for qa in paper.get("qas") or []:
                case = build_qasper_case(paper, qa, max_chars=max_chars, paper_id=str(pid), split=split)
                if case is not None:
                    out.append(case)
        return out

    dev_candidates = collect_from_split(dev_json, "dev")
    rng = random.Random(seed)
    if len(dev_candidates) >= limit:
        return rng.sample(dev_candidates, limit)

    remaining = limit - len(dev_candidates)
    train_candidates = collect_from_split(train_json, "train")
    extra = train_candidates if len(train_candidates) <= remaining else rng.sample(train_candidates, remaining)
    return dev_candidates + extra


def build_eval_suite(
    *,
    datasets: Sequence[str] = ALL_DATASETS,
    swe_limit: int = 10,
    mrcr_limit: int = 4,
    repobench_limit: int = 12,
    qasper_limit: int = 12,
    max_chars: int = 8000,
    mrcr_max_chars: int = 24000,
    seed: int = 42,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    selected = set(datasets)
    if "swe_bench" in selected:
        cases.extend(_load_swebench_cases(limit=swe_limit, max_chars=max_chars, seed=seed, cache_dir=cache_dir))
    if "mrcr" in selected:
        cases.extend(_load_mrcr_cases(limit=mrcr_limit, max_chars=mrcr_max_chars, seed=seed, cache_dir=cache_dir))
    if "repobench" in selected:
        cases.extend(_load_repobench_cases(limit=repobench_limit, max_chars=max_chars, seed=seed, cache_dir=cache_dir))
    if "qasper" in selected:
        cases.extend(_load_qasper_cases(limit=qasper_limit, max_chars=max_chars, seed=seed, cache_dir=cache_dir))
    return cases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 4-dataset public eval suite JSON for openspotlight-mini.")
    parser.add_argument(
        "--datasets",
        default=",".join(ALL_DATASETS),
        help="Comma-separated subset of swe_bench,mrcr,repobench,qasper",
    )
    parser.add_argument("--swe-limit", type=int, default=10)
    parser.add_argument("--mrcr-limit", type=int, default=4)
    parser.add_argument("--repobench-limit", type=int, default=12)
    parser.add_argument("--qasper-limit", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--mrcr-max-chars", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in datasets if d not in ALL_DATASETS]
    if unknown:
        parser.error(f"Unknown dataset(s): {', '.join(unknown)}")

    cases = build_eval_suite(
        datasets=datasets,
        swe_limit=args.swe_limit,
        mrcr_limit=args.mrcr_limit,
        repobench_limit=args.repobench_limit,
        qasper_limit=args.qasper_limit,
        max_chars=args.max_chars,
        mrcr_max_chars=args.mrcr_max_chars,
        seed=args.seed,
        cache_dir=args.cache_dir.expanduser(),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for c in cases:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    print(f"Wrote {len(cases)} cases to {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

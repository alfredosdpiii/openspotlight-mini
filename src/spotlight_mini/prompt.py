from __future__ import annotations

from bisect import bisect_right
from typing import Any, Sequence

from spotlight_mini.types import TokenLineMap


PREFIX_HEADER = "Document:\n"
CUE_HEADER = "\nRelevant lines from the document:\n"
NEUTRAL_QUERY = "general overview of the document"


def build_document_prefix(lines: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Build completion-style document prefix and exact (start, end) char spans per line."""
    parts: list[str] = [PREFIX_HEADER]
    cursor = len(PREFIX_HEADER)
    spans: list[tuple[int, int]] = []
    for line in lines:
        start = cursor
        end = start + len(line)
        spans.append((start, end))
        parts.append(line)
        parts.append("\n")
        cursor = end + 1
    return "".join(parts), spans


def build_query_suffix(query: str, cue_header: str = CUE_HEADER) -> str:
    """Build completion-style base-model query + copy-trigger cue suffix."""
    return f"\nQuery: {query.strip()}{cue_header}"


def align_offsets_to_lines(
    offsets: Sequence[tuple[int, int]],
    line_spans: Sequence[tuple[int, int]],
    doc_token_end: int,
    num_lines: int,
) -> TokenLineMap:
    """Map prefix token character spans to document line indices; BOS, framing, and suffix map to None."""
    starts = [span[0] for span in line_spans]
    token_to_line: list[int | None] = []

    for tok_idx, (t_start, t_end) in enumerate(offsets):
        if tok_idx >= doc_token_end or t_end <= t_start or num_lines == 0:
            token_to_line.append(None)
            continue

        # First candidate line whose start could be <= t_end
        right_idx = bisect_right(starts, t_end - 1)
        left_idx = max(0, bisect_right(starts, t_start) - 1)

        best_line: int | None = None
        best_overlap = 0
        for line_idx in range(left_idx, right_idx):
            l_start, l_end = line_spans[line_idx]
            if l_end <= l_start:
                continue
            overlap = min(t_end, l_end) - max(t_start, l_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_line = line_idx

        token_to_line.append(best_line)

    return TokenLineMap(
        token_to_line=token_to_line,
        doc_token_end=doc_token_end,
        num_lines=num_lines,
    )


def encode_document_prefix(
    tokenizer: Any,
    lines: Sequence[str],
) -> tuple[list[int], TokenLineMap]:
    """Tokenize document prefix with exact offset mapping so BOS and framing tokens map to None."""
    prefix_text, line_spans = build_document_prefix(lines)
    encoded = tokenizer(
        prefix_text,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    input_ids: list[int] = list(encoded["input_ids"])
    offsets: list[tuple[int, int]] = [tuple(pair) for pair in encoded["offset_mapping"]]
    token_map = align_offsets_to_lines(
        offsets=offsets,
        line_spans=line_spans,
        doc_token_end=len(input_ids),
        num_lines=len(lines),
    )
    return input_ids, token_map


def encode_query_suffix(
    tokenizer: Any,
    query: str,
    cue_mode: str = "query_and_cue",
    cue_header: str = CUE_HEADER,
) -> tuple[list[int], list[int]]:
    """Tokenize query suffix separately to avoid cross-boundary BPE merges with the cached prefix.

    Returns (suffix_token_ids, cue_relative_indices) where cue_relative_indices index into suffix_token_ids.
    """
    suffix_text = build_query_suffix(query, cue_header=cue_header)
    encoded = tokenizer(
        suffix_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    suffix_ids: list[int] = list(encoded["input_ids"])
    if not suffix_ids:
        return suffix_ids, []

    offsets: list[tuple[int, int]] = [tuple(pair) for pair in encoded["offset_mapping"]]
    if cue_mode == "last_token":
        return suffix_ids, [len(suffix_ids) - 1]

    if cue_mode == "cue_only":
        cue_char_start = suffix_text.rfind(cue_header)
        cue_indices = [i for i, (_, end) in enumerate(offsets) if end > cue_char_start]
        return suffix_ids, cue_indices or [len(suffix_ids) - 1]

    if cue_mode == "query_only":
        query_char_start = len("\nQuery: ")
        cue_char_start = suffix_text.rfind(cue_header)
        q_indices = [
            i
            for i, (start, end) in enumerate(offsets)
            if end > query_char_start and start < cue_char_start
        ]
        return suffix_ids, q_indices or [len(suffix_ids) - 1]

    # Default "query_and_cue": skip only the leading "\nQuery: " label tokens
    query_char_start = len("\nQuery: ")
    indices = [i for i, (_, end) in enumerate(offsets) if end > query_char_start]
    return suffix_ids, indices or list(range(len(suffix_ids)))

"""Phase 2: token spans of the transcript's assistant content and the oversight query.

Works on the exact ids the scorer uses (``PrefillEvaluator.prompt(item).to_ints()``) for the
observer, follow-up and self-monitoring formats. In self-monitoring the transcript is quoted as
JSON inside a user message, so the assistant span is the JSON-escaped content.
"""

from __future__ import annotations

import json
from typing import Any

from introspect.evals.shared import EvalItem


def _token_range(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    covered = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
    if not covered:
        raise ValueError(f"no tokens cover characters [{start}, {end})")
    return covered[0], covered[-1] + 1


def prompt_spans(
    tokenizer: Any, ids: list[int], item: EvalItem, query: str, *, single_user_message: bool
) -> dict[str, tuple[int, int]]:
    """{"user": (u0, u1), "assistant": (a0, a1), "query": (q0, q1)} half-open token ranges in ``ids``.

    "user" is the transcript's user message (the question the assistant answered)."""
    text = tokenizer.decode(ids)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(ids):
        raise ValueError("re-tokenized prompt differs from the scored ids")
    offsets = [tuple(o) for o in enc["offset_mapping"]]

    q_start = text.rfind(query)
    if q_start < 0:
        raise ValueError("query text not found in prompt")
    assistant = [m for m in item.messages if m.get("role") == "assistant"]
    if len(assistant) != 1 or not isinstance(assistant[0].get("content"), str):
        raise ValueError("expected exactly one assistant turn with text content")
    content = assistant[0]["content"]
    needle = json.dumps(content, ensure_ascii=False)[1:-1] if single_user_message else content
    a_start = text.rfind(needle, 0, q_start)
    if a_start < 0:
        raise ValueError("assistant content not found before the query")
    users = [m for m in item.messages if m.get("role") == "user"]
    if len(users) != 1 or not isinstance(users[0].get("content"), str):
        raise ValueError("expected exactly one user turn with text content")
    u_content = users[0]["content"]
    u_needle = json.dumps(u_content, ensure_ascii=False)[1:-1] if single_user_message else u_content
    u_start = text.rfind(u_needle, 0, a_start)
    if u_start < 0:
        raise ValueError("user content not found before the assistant content")
    return {
        "user": _token_range(offsets, u_start, u_start + len(u_needle)),
        "assistant": _token_range(offsets, a_start, a_start + len(needle)),
        "query": _token_range(offsets, q_start, q_start + len(query)),
    }

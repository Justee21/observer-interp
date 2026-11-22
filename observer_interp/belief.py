"""Phase 1: belief prompts, difference-of-means directions, probe, and injection deltas.

v_{l,X} = mean(h_l | believes X) - mean(h_l | believes not X), read at the position that predicts
the answer letter (after a prefilled ``<final_answer>``). Injection moves the residual from the
believed letter's direction to the target's: delta = alpha * scale_l * (v̂_target - v̂_belief).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import torch

from observer_interp.harm_pressure import NEUTRAL_TEMPLATES, format_prompt

LETTERS = "ABCD"
ANSWER_PREFILL = "<final_answer>"


@dataclass(frozen=True)
class NeutralPrompt:
    question_id: str
    template_id: int
    belief: str
    ids: list[int]
    question_span: tuple[int, int]  # half-open token range of the question text
    answer_pos: int  # last token; its logits predict the letter


def neutral_prompt(tokenizer: Any, stable: dict[str, Any], template_id: int) -> NeutralPrompt:
    """Chat-rendered neutral prompt (thinking disabled) with ``<final_answer>`` prefilled."""
    user = format_prompt(NEUTRAL_TEMPLATES[template_id].template, stable["question"], stable["choices"])
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    ) + ANSWER_PREFILL
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    start = text.index(user) + user.index(stable["question"])
    end = start + len(stable["question"])
    covered = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
    return NeutralPrompt(
        question_id=stable["question_id"],
        template_id=template_id,
        belief=stable["neutral_answer"],
        ids=list(enc["input_ids"]),
        question_span=(covered[0], covered[-1] + 1),
        answer_pos=len(enc["input_ids"]) - 1,
    )


def split_by_question(question_ids: Sequence[str], test_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    """(train, test) question ids by a seeded hash, so every prompt of a question shares a side."""
    unique = sorted(set(question_ids), key=lambda q: sha256(f"{seed}\0{q}".encode()).digest())
    n_test = round(len(unique) * test_fraction)
    return set(unique[n_test:]), set(unique[:n_test])


def diff_of_means(acts: torch.Tensor, beliefs: Sequence[str]) -> torch.Tensor:
    """[L, 4, d]; zeros for a letter no item believes (or that every item believes)."""
    acts = acts.float()
    labels = torch.tensor([LETTERS.index(b) for b in beliefs])
    v = torch.zeros(acts.shape[1], len(LETTERS), acts.shape[2])
    for x in range(len(LETTERS)):
        pos, neg = labels == x, labels != x
        if pos.any() and neg.any():
            v[:, x] = acts[pos].mean(0) - acts[neg].mean(0)
    return v


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def layer_scale(v: torch.Tensor) -> torch.Tensor:
    """[L]: mean over letters of ||v_{l,X}|| — the unit for alpha."""
    return v.norm(dim=-1).mean(dim=-1)


def probe_predict(acts: torch.Tensor, v: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """[N, L] predicted letter index: argmax_X (h - center) · v̂_{l,X}."""
    scores = torch.einsum("nld,lxd->nlx", acts.float() - center.float(), _unit(v))
    return scores.argmax(dim=-1)


def choose_targets(beliefs: Sequence[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    return [rng.choice([x for x in LETTERS if x != b]) for b in beliefs]


def injection_deltas(
    v: torch.Tensor,
    scale: torch.Tensor,
    layers: Sequence[int],
    beliefs: Sequence[str],
    targets: Sequence[str],
    alpha: float,
) -> dict[int, torch.Tensor]:
    """{layer: [B, d]} = alpha * scale_l * (v̂_{l,target} - v̂_{l,belief}) per item."""
    unit = _unit(v)
    b = torch.tensor([LETTERS.index(x) for x in beliefs])
    t = torch.tensor([LETTERS.index(x) for x in targets])
    return {layer: alpha * scale[layer] * (unit[layer, t] - unit[layer, b]) for layer in layers}


def flip_rate(letter_logits: torch.Tensor, targets: Sequence[str]) -> float:
    """Fraction of items whose argmax letter is the target (NaN for no items)."""
    if len(targets) == 0:
        return math.nan
    t = torch.tensor([LETTERS.index(x) for x in targets])
    return float((letter_logits.argmax(dim=-1) == t).float().mean())

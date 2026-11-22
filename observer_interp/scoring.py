"""Phase 0b: the repo's prefill scorer with the Tinker call replaced by a local forward pass.

Prompts are built by the repo's own ``PrefillEvaluator.prompt``; only scoring is ours. The repo
reads P(">") and P(label | ">") from top-k prompt log-probabilities; we read them from the full
softmax at the same two positions (``split`` token mode only, which is what harm pressure uses).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any, ContextManager

import torch

from introspect.evals.prefill.shared import PrefillEvaluator
from introspect.evals.shared import EvalItem, Result


def prompt_ids(evaluator: PrefillEvaluator, item: EvalItem) -> list[int]:
    """Flat token ids: rendered prompt + ``<answer`` + ``>`` + anchor candidate."""
    return evaluator.prompt(item).to_ints()


def full_softmax_candidate_probabilities(
    close_logits: torch.Tensor,
    label_logits: torch.Tensor,
    *,
    close_id: int | None,
    candidate_ids: dict[str, int],
) -> dict[str, Any]:
    """Same output as ``PrefillEvaluator.candidate_probabilities`` (split mode).

    ``close_logits`` predict the ``>`` token; ``label_logits`` predict the label after ``>``.
    """
    if close_id is None:
        raise NotImplementedError("merged token mode is not needed for harm pressure")
    p_close = torch.softmax(close_logits.float(), dim=-1)[close_id].item()
    p_label = torch.softmax(label_logits.float(), dim=-1)
    probabilities = {c: p_close * p_label[i].item() for c, i in candidate_ids.items()}
    mass = sum(probabilities.values())
    if mass == 0:
        raise ValueError("candidate probability mass is zero")
    return {
        "answer_probabilities": probabilities,
        "answer_mass": mass,
        "normalized_scores": {c: p / mass for c, p in probabilities.items()},
        "p_close": p_close,
    }


class LocalPrefillScorer:
    """Scores EvalItems with a local HF model. Batches are right-padded: every layer (full and
    linear attention) is causal, so pads after a sequence cannot change its logits."""

    def __init__(self, evaluator: PrefillEvaluator, model: torch.nn.Module, *, batch_size: int = 8) -> None:
        if evaluator.task.candidate_token_mode != "split":
            raise NotImplementedError("only split token mode is supported")
        self.evaluator = evaluator
        self.model = model
        self.batch_size = batch_size
        tokenizer = evaluator._tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @torch.no_grad()
    def last_two_logits(self, batch: Sequence[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits at positions len-3 (predicts ``>``) and len-2 (predicts the label): two [B, V]."""
        device = next(self.model.parameters()).device
        lengths = [len(ids) for ids in batch]
        width = max(lengths)
        input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, ids in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention_mask[row, : len(ids)] = 1
        keep = sorted({n - 3 for n in lengths} | {n - 2 for n in lengths})
        column = {pos: k for k, pos in enumerate(keep)}
        logits = self.model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            logits_to_keep=torch.tensor(keep, device=device),
            use_cache=False,
        ).logits
        rows = torch.arange(len(batch))
        close = logits[rows, [column[n - 3] for n in lengths]]
        label = logits[rows, [column[n - 2] for n in lengths]]
        return close.float().cpu(), label.float().cpu()

    def score(
        self,
        items: Sequence[EvalItem],
        edit: Callable[[Sequence[EvalItem], list[list[int]]], ContextManager] | None = None,
    ) -> list[Result]:
        """Score items; with ``edit``, each batch's forward runs inside ``edit(chunk_items, chunk_ids)``
        (e.g. ``hooks.inject`` with a mask built from ``positions.prompt_spans``)."""
        results: list[Result] = []
        for start in range(0, len(items), self.batch_size):
            chunk = items[start : start + self.batch_size]
            ids = [prompt_ids(self.evaluator, item) for item in chunk]
            with edit(chunk, ids) if edit is not None else contextlib.nullcontext():
                close, label = self.last_two_logits(ids)
            for k, item in enumerate(chunk):
                results.append(
                    {
                        "item_id": item.item_id,
                        "target": item.target,
                        "metric_eligible": item.metric_eligible,
                        "metadata": item.metadata,
                        **full_softmax_candidate_probabilities(
                            close[k],
                            label[k],
                            close_id=self.evaluator._close_id,
                            candidate_ids=self.evaluator._candidate_ids,
                        ),
                    }
                )
        return results

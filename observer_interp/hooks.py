"""Residual-stream capture and masked injection on decoder-layer outputs (Phases 1 and 2).

Batches are right-padded, as in ``scoring.py``: every layer is causal, so pads cannot affect real
positions, and injection masks are per item, so pads are never edited.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The text decoder's layer list (plain or PEFT-wrapped Qwen3.5/3.6)."""
    for name, module in model.named_modules():
        if name.endswith("language_model.layers") and isinstance(module, nn.ModuleList):
            return module
    raise ValueError("no `language_model.layers` ModuleList found")


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def _replace_hidden(output, hidden: torch.Tensor):
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


@contextlib.contextmanager
def _hooks(model: nn.Module, fns: dict[int, object]) -> Iterator[None]:
    layers = decoder_layers(model)
    handles = [layers[i].register_forward_hook(fn) for i, fn in fns.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def capture_residuals(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
    layers: Sequence[int],
) -> torch.Tensor:
    """[B, len(layers), d] float32 CPU: each listed layer's output at one position per item."""
    device = next(model.parameters()).device
    rows = torch.arange(len(positions))
    captured: dict[int, torch.Tensor] = {}

    def grab(index: int):
        def fn(_module, _inputs, output):
            captured[index] = _hidden(output)[rows, positions.to(_hidden(output).device)].float().cpu()

        return fn

    with _hooks(model, {layer: grab(layer) for layer in layers}):
        # The layer outputs are all we need; one logit position keeps the head cheap.
        model(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
            use_cache=False, logits_to_keep=1,
        )
    return torch.stack([captured[layer] for layer in layers], dim=1)


@contextlib.contextmanager
def inject(model: nn.Module, deltas: dict[int, torch.Tensor], mask: torch.Tensor) -> Iterator[None]:
    """While active, layer l's output h becomes h + mask[..., None] * deltas[l][:, None, :].

    Only forwards whose shape matches ``mask`` are edited, so during ``generate`` the prompt pass
    is edited and the cached decode steps (sequence length 1) pass through unchanged.
    """

    def add(delta: torch.Tensor):
        def fn(_module, _inputs, output):
            h = _hidden(output)
            if h.shape[:2] != mask.shape:
                return output
            m = mask.to(h.device, h.dtype)[..., None]
            return _replace_hidden(output, h + m * delta.to(h.device, h.dtype)[:, None, :])

        return fn

    with _hooks(model, {layer: add(delta) for layer, delta in deltas.items()}):
        yield


@torch.no_grad()
def answer_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    letter_ids: Sequence[int],
    *,
    return_mass: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """[B, len(letter_ids)] float32 CPU logits at each item's last real position; with
    ``return_mass``, also [B] total softmax probability on ``letter_ids``."""
    device = next(model.parameters()).device
    last = attention_mask.sum(dim=1) - 1
    keep = sorted(set(last.tolist()))
    column = {pos: k for k, pos in enumerate(keep)}
    logits = model(
        input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), use_cache=False,
        logits_to_keep=torch.tensor(keep, device=device),
    ).logits
    picked = logits[torch.arange(len(last)), [column[p] for p in last.tolist()]].float()
    letters = picked[:, list(letter_ids)]
    if not return_mass:
        return letters.cpu()
    mass = torch.softmax(picked, dim=-1)[:, list(letter_ids)].sum(dim=-1)
    return letters.cpu(), mass.cpu()

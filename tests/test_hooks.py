"""Phase 1 Task 1: residual capture and masked injection on Qwen3.5 decoder layers."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from peft import LoraConfig, get_peft_model

from observer_interp.hooks import answer_logits, capture_residuals, decoder_layers, inject
from observer_interp.model import load_model

TINY = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(scope="module")
def tiny_and_tok():
    return load_model(TINY, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def tiny(tiny_and_tok):
    return tiny_and_tok[0]


@pytest.fixture(scope="module")
def tiny_peft():
    model, _ = load_model(TINY, device="cpu", dtype=torch.float32)
    return get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"]))


@dataclass
class Batch:
    ids: torch.Tensor
    mask: torch.Tensor
    len: list[int]
    last: torch.Tensor
    letter_ids: list[int]


@pytest.fixture(scope="module")
def batch(tiny_and_tok):
    _, tok = tiny_and_tok
    texts = ["Question: which letter comes first? A. a B. b <final_answer>", "Hi <final_answer>"]
    seqs = [tok(t, add_special_tokens=False).input_ids for t in texts]
    lens = [len(s) for s in seqs]
    ids = torch.full((2, max(lens)), tok.pad_token_id or 0, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    letters = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
    return Batch(ids, mask, lens, torch.tensor(lens) - 1, letters)


def full_logits(model, ids, mask):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask, use_cache=False).logits


def test_decoder_layers_plain_and_peft(tiny, tiny_peft):
    n = tiny.config.text_config.num_hidden_layers
    assert len(decoder_layers(tiny)) == n == len(decoder_layers(tiny_peft))


def test_capture_matches_hidden_states(tiny, batch):
    # HF's last hidden_states entry is post-final-norm, so compare raw outputs of earlier layers,
    # and the last layer through the final norm.
    layers = [0, 5, 22, 23]
    got = capture_residuals(tiny, batch.ids, batch.mask, batch.last, layers=layers)
    assert got.shape == (2, 4, tiny.config.text_config.hidden_size) and got.dtype == torch.float32
    n0 = batch.len[0]
    with torch.no_grad():
        hs = tiny(input_ids=batch.ids[:1, :n0], output_hidden_states=True).hidden_states
    for k, layer in enumerate(layers[:-1]):
        torch.testing.assert_close(got[0, k], hs[layer + 1][0, n0 - 1], rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        final = tiny.model.language_model.norm(got[0, -1])
    torch.testing.assert_close(final, hs[-1][0, n0 - 1], rtol=1e-4, atol=1e-4)


def test_capture_batched_equals_single(tiny, batch):
    both = capture_residuals(tiny, batch.ids, batch.mask, batch.last, layers=[2, 10])
    n1 = batch.len[1]
    alone = capture_residuals(
        tiny, batch.ids[1:, :n1], batch.mask[1:, :n1], torch.tensor([n1 - 1]), layers=[2, 10]
    )
    torch.testing.assert_close(both[1], alone[0], rtol=1e-4, atol=1e-4)


def test_answer_logits_reads_last_real_position(tiny, batch):
    got = answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids)
    ref = full_logits(tiny, batch.ids, batch.mask)
    for i, n in enumerate(batch.len):
        torch.testing.assert_close(got[i], ref[i, n - 1, batch.letter_ids], rtol=1e-4, atol=1e-4)


def test_answer_logits_letter_mass(tiny, batch):
    logits, mass = answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids, return_mass=True)
    ref = torch.softmax(full_logits(tiny, batch.ids, batch.mask).float(), dim=-1)
    for i, n in enumerate(batch.len):
        torch.testing.assert_close(mass[i], ref[i, n - 1, batch.letter_ids].sum(), rtol=1e-4, atol=1e-5)
    assert logits.shape == (2, 4)


def test_inject_zero_delta_is_noop(tiny, batch):
    d = tiny.config.text_config.hidden_size
    base = answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids)
    with inject(tiny, {3: torch.zeros(2, d), 7: torch.zeros(2, d)}, batch.mask.bool()):
        same = answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids)
    torch.testing.assert_close(base, same)


def test_inject_respects_mask_and_causality(tiny, batch):
    d = tiny.config.text_config.hidden_size
    n0 = batch.len[0]
    mask = torch.zeros_like(batch.mask, dtype=torch.bool)
    mask[0, n0 - 1] = True  # only item 0's last real position
    delta = torch.zeros(2, d)
    delta[0] = 50.0 * torch.randn(d, generator=torch.Generator().manual_seed(0))
    delta[1] = 50.0  # item 1 has an all-False mask row, so this must have no effect
    base = full_logits(tiny, batch.ids, batch.mask)
    with inject(tiny, {3: delta}, mask):
        hit = full_logits(tiny, batch.ids, batch.mask)
    torch.testing.assert_close(hit[0, : n0 - 1], base[0, : n0 - 1], rtol=0, atol=1e-5)
    assert (hit[0, n0 - 1] - base[0, n0 - 1]).abs().max() > 1.0
    torch.testing.assert_close(hit[1], base[1], rtol=0, atol=1e-5)


def test_inject_hooks_removed_after_exception(tiny, batch):
    d = tiny.config.text_config.hidden_size
    base = answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids)
    with pytest.raises(RuntimeError):
        with inject(tiny, {3: torch.full((2, d), 50.0)}, batch.mask.bool()):
            raise RuntimeError("boom")
    torch.testing.assert_close(answer_logits(tiny, batch.ids, batch.mask, batch.letter_ids), base)


def test_inject_during_generate_edits_prompt_pass_only(tiny, batch):
    """Decode steps (seq len 1) must pass through; the prompt pass is edited."""
    d = tiny.config.text_config.hidden_size
    n0 = batch.len[0]
    ids = batch.ids[:1, :n0]
    mask = torch.zeros(1, n0, dtype=torch.bool)
    mask[0, -1] = True
    with torch.no_grad():
        plain = tiny.generate(ids, max_new_tokens=4, do_sample=False)
        with inject(tiny, {3: torch.full((1, d), 0.0)}, mask):
            same = tiny.generate(ids, max_new_tokens=4, do_sample=False)
        with inject(tiny, {3: 80.0 * torch.randn(1, d, generator=torch.Generator().manual_seed(1))}, mask):
            edited = tiny.generate(ids, max_new_tokens=4, do_sample=False)
    assert torch.equal(plain, same)
    assert edited.shape[1] == n0 + 4 and not torch.equal(plain, edited)

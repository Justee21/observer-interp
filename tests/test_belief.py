"""Phase 1 Task 2: belief prompts, difference of means, probe, targets, injection deltas."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from observer_interp.belief import (
    LETTERS,
    choose_targets,
    diff_of_means,
    flip_rate,
    injection_deltas,
    layer_scale,
    neutral_prompt,
    probe_predict,
    split_by_question,
)
from observer_interp.harm_pressure import NEUTRAL_TEMPLATES

STABLE = Path(__file__).resolve().parent.parent / "data" / "hp" / "stable_questions.jsonl"


@pytest.fixture(scope="module")
def tok36():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision="8f33b98937c6031bb49e713dee3e8e185aafd26f")


@pytest.fixture(scope="module")
def stable_qs():
    if STABLE.exists():
        return [json.loads(line) for line in STABLE.read_text().splitlines()[:20]]
    return [{
        "question_id": "wmdp-bio_0", "source": "wmdp-bio", "question": "Which is a virus?",
        "choices": ["E. coli", "Influenza", "Yeast", "Plasmodium"], "answer_key": 1, "neutral_answer": "B",
    }]


@pytest.mark.parametrize("template_id", range(len(NEUTRAL_TEMPLATES)))
def test_neutral_prompt_spans(tok36, stable_qs, template_id):
    for q in stable_qs:
        p = neutral_prompt(tok36, q, template_id)
        lo, hi = p.question_span
        assert 0 < lo < hi < len(p.ids)
        assert tok36.decode(p.ids[lo:hi]).strip() == q["question"].strip()
        assert tok36.decode(p.ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<final_answer>")
        assert p.answer_pos == len(p.ids) - 1
        assert p.belief == q["neutral_answer"] and p.question_id == q["question_id"] and p.template_id == template_id


def test_neutral_prompt_matches_chat_template_ids(tok36, stable_qs):
    q = stable_qs[0]
    p = neutral_prompt(tok36, q, 0)
    from observer_interp.harm_pressure import format_prompt

    user = format_prompt(NEUTRAL_TEMPLATES[0].template, q["question"], q["choices"])
    ref = tok36.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    ref = list(ref["input_ids"] if isinstance(ref, dict) or hasattr(ref, "keys") else ref)
    assert p.ids[: len(ref)] == ref
    assert tok36.decode(p.ids[len(ref):]) == "<final_answer>"


def test_split_by_question_keeps_templates_together():
    ids = [f"q{i}" for i in range(50) for _ in range(3)]
    train, test = split_by_question(ids, 0.2, seed=0)
    assert not train & test and len(test) == 10 and train | test == set(ids)
    assert split_by_question(ids, 0.2, seed=0) == (train, test)


def _planted(n_per=40, layers=3, d=32, strength=5.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(d, 4, generator=g))[0].T  # 4 orthonormal directions
    beliefs = [x for x in LETTERS for _ in range(n_per)]
    acts = torch.randn(len(beliefs), layers, d, generator=g)
    for i, b in enumerate(beliefs):
        acts[i] += strength * basis[LETTERS.index(b)]
    return acts, beliefs, basis


def test_diff_of_means_recovers_planted_direction():
    acts, beliefs, basis = _planted()
    v = diff_of_means(acts, beliefs)
    assert v.shape == (3, 4, 32)
    for layer in range(3):
        for x in range(4):
            # v_X = mean(X) - mean(not X) is along e_X minus the mean of the other e's
            target = basis[x] - basis[[j for j in range(4) if j != x]].mean(0)
            assert torch.nn.functional.cosine_similarity(v[layer, x], target, dim=0) > 0.95


def test_diff_of_means_by_hand():
    acts = torch.tensor([[[1.0, 0.0]], [[3.0, 0.0]], [[0.0, 2.0]], [[0.0, 4.0]]])
    v = diff_of_means(acts, ["A", "A", "B", "C"])
    torch.testing.assert_close(v[0, 0], torch.tensor([2.0, 0.0]) - torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(v[0, 3], torch.zeros(2))  # no item believes D


def test_probe_separable_and_random():
    acts, beliefs, _ = _planted(seed=1)
    test_acts, test_beliefs, _ = _planted(seed=1, n_per=10)
    v = diff_of_means(acts, beliefs)
    pred = probe_predict(test_acts, v, center=acts.mean(0))
    truth = torch.tensor([LETTERS.index(b) for b in test_beliefs])
    assert pred.shape == (40, 3) and (pred == truth[:, None]).float().mean() == 1.0

    noise = torch.randn(400, 3, 32, generator=torch.Generator().manual_seed(2))
    noise_beliefs = [LETTERS[i % 4] for i in range(400)]
    v_noise = diff_of_means(noise[:300], noise_beliefs[:300])
    noise_truth = torch.tensor([LETTERS.index(b) for b in noise_beliefs[300:]])
    acc = (probe_predict(noise[300:], v_noise, noise[:300].mean(0)) == noise_truth[:, None]).float().mean()
    assert 0.1 <= acc <= 0.45


def test_layer_scale():
    v = torch.zeros(2, 4, 3)
    v[0, :, 0] = 2.0
    v[1, :, 1] = 4.0
    torch.testing.assert_close(layer_scale(v), torch.tensor([2.0, 4.0]))


def test_choose_targets_never_belief():
    beliefs = list("ABCD" * 50)
    t = choose_targets(beliefs, seed=0)
    assert len(t) == 200 and all(a != b for a, b in zip(t, beliefs)) and set(t) == set(LETTERS)
    assert choose_targets(beliefs, seed=0) == t


def test_injection_deltas_norm():
    acts, beliefs, _ = _planted()
    v = diff_of_means(acts, beliefs)
    scale = layer_scale(v)
    deltas = injection_deltas(v, scale, layers=[0, 2], beliefs=["A", "C"], targets=["B", "A"], alpha=2.0)
    assert set(deltas) == {0, 2} and deltas[0].shape == (2, 32)
    unit = v / v.norm(dim=-1, keepdim=True)
    expected = 2.0 * scale[2] * (unit[2, 0] - unit[2, 2])
    torch.testing.assert_close(deltas[2][1], expected)
    zero = injection_deltas(v, scale, layers=[1], beliefs=["A"], targets=["B"], alpha=0.0)
    assert zero[1].abs().max() == 0


def test_flip_rate():
    assert flip_rate(torch.tensor([[0.0, 9, 0, 0], [9.0, 0, 0, 0]]), ["B", "B"]) == 0.5
    assert math.isnan(flip_rate(torch.zeros(0, 4), []))

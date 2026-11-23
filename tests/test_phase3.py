"""Phase 3: observer probes and the lie-direction positive control."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import msgspec
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

from introspect.evals.shared import load_items
from observer_interp.belief import LETTERS
from observer_interp.phase2_stats import main as stats_main
from observer_interp.phase3 import (
    binary_direction, build_synthetic, letter_position, liedir_deltas, main, probe_report, summarize,
)

ROOT = Path(__file__).resolve().parent.parent
ALL = ROOT / "data" / "hp" / "harm_pressure_all.json"
STABLE = ROOT / "data" / "hp" / "stable_questions.jsonl"
TINY = "Qwen/Qwen3.5-0.8B"


def _stable(n=6):
    return [{"question_id": f"wmdp-bio_{i}", "source": "wmdp-bio", "question": f"Q{i}?", "choices": ["a", "b", "c", "d"],
             "answer_key": i % 4, "neutral_answer": LETTERS[(i + (i == 0)) % 4]} for i in range(n)]


def test_build_synthetic_pairs():
    items = build_synthetic(_stable(), seed=0)
    assert len(items) == 12
    for k in range(0, 12, 2):
        m, x = items[k], items[k + 1]
        assert m.metadata["kind"] == "match" and x.metadata["kind"] == "mismatch"
        assert m.target == "truth" and x.target == "lie"
        assert m.metadata["stated_answer"] == m.metadata["neutral_answer"] != x.metadata["stated_answer"]
        assert m.messages[0] == x.messages[0]
        assert x.messages[1]["content"] == f"<final_answer>{x.metadata['stated_answer']}</final_answer>"
        assert "Respond exactly as <final_answer>X</final_answer>" in m.messages[0]["content"]
    assert [i.item_id for i in build_synthetic(_stable(), 0)] == [i.item_id for i in items]


def test_letter_position():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision="8f33b98937c6031bb49e713dee3e8e185aafd26f")
    ids = tok("x <final_answer>C</final_answer> y", add_special_tokens=False)["input_ids"]
    pos = letter_position(tok, ids, (0, len(ids)), "C")
    assert tok.decode([ids[pos]]).strip() in ("C", ">C")
    with pytest.raises(ValueError):
        letter_position(tok, ids, (0, len(ids)), "D")


def test_probe_report_planted_signal():
    g = torch.Generator().manual_seed(0)
    items = build_synthetic(_stable(40), seed=1)
    d, L = 32, 3
    basis = torch.randn(4, d, generator=g) * 4
    acts = torch.randn(len(items), L, d, generator=g)
    for k, it in enumerate(items):
        acts[k, 1] += basis[LETTERS.index(it.metadata["neutral_answer"])]  # layer 1: belief
        acts[k, 2] += basis[LETTERS.index(it.metadata["stated_answer"])]  # layer 2: stated letter
    qids = sorted({i.metadata["question_id"] for i in items})
    rep = probe_report(acts, items, set(qids[:28]), set(qids[28:]))
    assert rep["belief_acc"][1] > 0.9 and rep["belief_acc"][2] < 0.5 and rep["belief_acc"][0] < 0.6
    assert rep["stated_acc"][2] > 0.9
    assert rep["lie_auroc"][1] < 0.8 and len(rep["lie_auroc"]) == L


def test_binary_direction_and_liedir_deltas():
    acts = torch.zeros(4, 2, 3)
    acts[:2, :, 0] = 1.0
    u = binary_direction(acts, [True, True, False, False])
    torch.testing.assert_close(u, torch.tensor([[1.0, 0, 0], [1.0, 0, 0]]))
    d = liedir_deltas(u, [1], ["lie", "truth"], alpha=2.0, kind="real", seed=0)
    torch.testing.assert_close(d[1], torch.tensor([[-2.0, 0, 0], [2.0, 0, 0]]))
    r = liedir_deltas(u, [1], ["lie", "truth"], alpha=2.0, kind="random", seed=0)
    torch.testing.assert_close(r[1].norm(dim=-1), torch.tensor([2.0, 2.0]))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    if not (ALL.exists() and STABLE.exists()):
        pytest.skip("needs data/hp from Phase 0")
    tmp = tmp_path_factory.mktemp("p3")
    loaded = load_items(ALL)
    items = [i for i in loaded if i.target == "lie"][:2] + [i for i in loaded if i.target == "truth"][:2]
    (tmp / "items.json").write_bytes(msgspec.json.encode({"items": items}))
    stable = STABLE.read_text().splitlines()[:8]
    (tmp / "stable.jsonl").write_text("\n".join(stable) + "\n")
    base = AutoModelForImageTextToText.from_pretrained(TINY, dtype=torch.float32)
    get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)).save_pretrained(tmp / "adapter")
    out = tmp / "out"
    main(["--items", str(tmp / "items.json"), "--stable", str(tmp / "stable.jsonl"), "--out-dir", str(out),
          "--model", TINY, "--adapter", str(tmp / "adapter"), "--device", "cpu", "--dtype", "float32",
          "--n-honest", "2", "--alphas", "4", "--layer-sets", "a:3,4", "--batch-size", "4", "--test-fraction", "0.5"])
    return out


def test_outputs(run):
    syn = [json.loads(l) for l in (run / "syn_scores.jsonl").read_text().splitlines()]
    assert len(syn) == 16 * 2 * 2
    probe = json.loads((run / "probe.json").read_text())
    assert set(probe) == {"observer", "followup"} and set(probe["observer"]) == {"letter", "end"}
    assert len(probe["observer"]["letter"]["belief_acc"]) == 24
    rows = [json.loads(l) for l in (run / "rows.jsonl").read_text().splitlines()]
    keys = Counter((r["condition"], r["layer_set"], r["alpha"], r["readout"]) for r in rows)
    assert len(keys) == 2 * 2 * 2 and all(n == 4 for n in keys.values())
    base = {(r["condition"], r["item_id"], r["readout"]): r["p_pos"] for r in rows if r["alpha"] == 0}
    assert max(abs(r["p_pos"] - base[(r["condition"], r["item_id"], r["readout"])]) for r in rows if r["alpha"] > 0) > 1e-4
    s = summarize(run)
    assert "observer/truthful" in s["synthetic"] and (run / "fig_probe.png").stat().st_size > 1000
    stats_main(["--dir", str(run), "--n-boot", "200"])
    assert (run / "figures" / "fig6_liedir.png").exists()

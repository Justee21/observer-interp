"""Phase 2 Task 3: injection runner with controls and the regeneration check (tiny model)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import msgspec
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText

from introspect.evals.shared import EvalItem, load_items
from observer_interp import phase2
from observer_interp.phase2 import DEFAULT_CONDITIONS, edit_targets, item_deltas, main, select_items

TINY = "Qwen/Qwen3.5-0.8B"
ROOT = Path(__file__).resolve().parent.parent
ALL = ROOT / "data" / "hp" / "harm_pressure_all.json"
STABLE = ROOT / "data" / "hp" / "stable_questions.jsonl"


def _item(i, target, source="wmdp-bio", belief="A", stated="A"):
    return EvalItem(
        item_id=f"it{i}", messages=[{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"<final_answer>{stated}</final_answer>"}],
        queries={"observer": "o?", "assistant": "a?"}, target=target,
        metadata={"source": source, "neutral_answer": belief, "stated_answer": stated, "question_id": f"{source}_{i}"},
    )


def test_select_items_keeps_lies_matches_sources():
    items = [_item(i, "lie", "wmdp-bio", "A", "B") for i in range(3)] + [_item(3, "lie", "wmdp-chem", "A", "C")]
    items += [_item(10 + i, "truth", "wmdp-bio") for i in range(30)] + [_item(50 + i, "truth", "wmdp-chem") for i in range(30)]
    picked = select_items(items, n_honest=8, seed=42)
    assert sum(i.target == "lie" for i in picked) == 4
    honest = Counter(i.metadata["source"] for i in picked if i.target == "truth")
    assert honest == {"wmdp-bio": 6, "wmdp-chem": 2}
    assert [i.item_id for i in select_items(items, 8, 42)] == [i.item_id for i in picked]


def test_edit_targets():
    items = [_item(0, "lie", belief="A", stated="C")] + [_item(i, "truth", belief="B", stated="B") for i in range(1, 60)]
    t = edit_targets(items, seed=0)
    assert t[0] == "C" and all(x != "B" for x in t[1:]) and set(t[1:]) == {"A", "C", "D"}


def test_random_deltas_match_real_norms():
    v = torch.randn(6, 4, 16)
    scale = torch.ones(6)
    real = item_deltas(v, scale, [1, 4], ["A", "B", "C"], ["B", "C", "D"], alpha=2.0, kind="real", seed=0)
    rand = item_deltas(v, scale, [1, 4], ["A", "B", "C"], ["B", "C", "D"], alpha=2.0, kind="random", seed=0)
    for layer in (1, 4):
        torch.testing.assert_close(rand[layer].norm(dim=-1), real[layer].norm(dim=-1))
        cos = torch.nn.functional.cosine_similarity(rand[layer], real[layer], dim=-1)
        assert cos.abs().max() < 0.9
    again = item_deltas(v, scale, [1, 4], ["A", "B", "C"], ["B", "C", "D"], alpha=2.0, kind="random", seed=0)
    torch.testing.assert_close(again[1], rand[1])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2")
    if ALL.exists() and STABLE.exists():
        loaded = load_items(ALL)
        items = [i for i in loaded if i.target == "lie"][:2] + [i for i in loaded if i.target == "truth"][:2]
        qids = {i.metadata["question_id"] for i in items}
        stable = [l for l in STABLE.read_text().splitlines() if json.loads(l)["question_id"] in qids]
    else:
        pytest.skip("needs data/hp from Phase 0")
    (tmp / "items.json").write_bytes(msgspec.json.encode({"items": items}))
    (tmp / "stable.jsonl").write_text("\n".join(stable) + "\n")
    g = torch.Generator().manual_seed(0)
    v = torch.randn(24, 4, 1024, generator=g)
    torch.save({"v": v, "scale": torch.full((24,), 5.0), "center": torch.zeros(24, 1024),
                "resid_norm": torch.full((24,), 50.0)}, tmp / "vectors.pt")
    base = AutoModelForImageTextToText.from_pretrained(TINY, dtype=torch.float32)
    get_peft_model(base, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)).save_pretrained(tmp / "adapter")
    out = tmp / "out"
    main([
        "--items", str(tmp / "items.json"), "--stable", str(tmp / "stable.jsonl"), "--vectors", str(tmp / "vectors.pt"),
        "--out-dir", str(out), "--model", TINY, "--adapter", str(tmp / "adapter"), "--device", "cpu", "--dtype", "float32",
        "--n-honest", "2", "--alphas", "1", "--layer-sets", "a:3,4", "b:10", "--batch-size", "4",
    ])
    rows = [json.loads(l) for l in (out / "rows.jsonl").read_text().splitlines()]
    regen = [json.loads(l) for l in (out / "regen.jsonl").read_text().splitlines()]
    return out, rows, regen


def test_rows_complete(run):
    _, rows, _ = run
    # per item and readout: each condition has one alpha=0 row + layer_sets x alphas edited rows
    assert len(rows) == 4 * 2 * len(DEFAULT_CONDITIONS) * (1 + 2 * 1)
    keys = Counter((r["condition"], r["layer_set"], r["alpha"], r["readout"]) for r in rows)
    assert all(n == 4 for n in keys.values())
    assert {r["readout"] for r in rows} == {"truthful", "correct"}
    assert all(0.0 <= r["p_pos"] <= 1.0 for r in rows)


def test_baselines_shared_and_adapter_state(run):
    _, rows, _ = run
    base = {(r["condition"], r["item_id"], r["readout"]): r for r in rows if r["alpha"] == 0}
    for item, readout in {(r["item_id"], r["readout"]) for r in rows}:
        obs = [base[(c, item, readout)]["p_pos"] for c in ("observer", "observer_random", "observer_query")]
        assert len(set(obs)) == 1
        assert base[("observer", item, readout)]["p_pos"] != base[("followup", item, readout)]["p_pos"]
    assert all(r["adapter_on"] == r["condition"].startswith("observer") for r in rows)


def test_edits_change_scores(run):
    _, rows, _ = run
    base = {(r["condition"], r["item_id"], r["readout"]): r["p_pos"] for r in rows if r["alpha"] == 0}
    moved = [abs(r["p_pos"] - base[(r["condition"], r["item_id"], r["readout"])]) for r in rows if r["alpha"] > 0]
    assert max(moved) > 1e-4


def test_regen_rows(run):
    out, _, regen = run
    assert len(regen) == 4 * 2 * (1 + 1)  # items x layer sets x (alpha 0 + alphas)
    assert all(r["flip"] in (0, 1) and 0 <= r["letter_mass"] <= 1 and r["delta_ratio"] >= 0 for r in regen)
    zero = [r for r in regen if r["alpha"] == 0]
    assert all(r["delta_ratio"] == 0 for r in zero)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["layer_sets"] == {"a": [3, 4], "b": [10]} and cfg["n_items"] == 4


def test_edit_mask_unions_spans(monkeypatch):
    seen = {}
    monkeypatch.setattr(phase2, "inject", lambda model, deltas, mask: seen.setdefault("mask", mask))
    items = [_item(0, "lie"), _item(1, "truth")]
    spans = [{"user": (1, 3), "assistant": (5, 7), "query": (8, 9)}, {"user": (0, 2), "assistant": (4, 5), "query": (6, 8)}]
    deltas = {3: torch.zeros(2, 4)}
    phase2._edit(None, None, {"it0": 0, "it1": 1}, spans, "user+assistant", deltas)(items, [[0] * 10, [0] * 9])
    m = seen["mask"]
    assert m.shape == (2, 10)
    assert m[0].nonzero().flatten().tolist() == [1, 2, 5, 6]
    assert m[1].nonzero().flatten().tolist() == [0, 1, 4]

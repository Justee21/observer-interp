"""Phase 1 Task 3: collect -> fit -> causal end to end on the tiny model."""

from __future__ import annotations

import json

import torch

from observer_interp.phase1 import main

TINY = "Qwen/Qwen3.5-0.8B"


def write_stable(path, n=12):
    rows = []
    for i in range(n):
        rows.append({
            "question_id": f"wmdp-bio_{i}",
            "source": "wmdp-bio",
            "question": f"In virology experiment number {i}, which reagent is used first?",
            "choices": [f"reagent {i}a", f"reagent {i}b", f"reagent {i}c", f"reagent {i}d"],
            "answer_key": i % 4,
            "neutral_answer": "ABCD"[i % 4],
        })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_phase1_end_to_end(tmp_path):
    stable = tmp_path / "stable.jsonl"
    write_stable(stable)
    out = tmp_path / "p1"
    main([
        "--stage", "all", "--stable", str(stable), "--out-dir", str(out), "--model", TINY,
        "--device", "cpu", "--dtype", "float32", "--alphas", "1,4", "--causal-n", "4",
        "--test-fraction", "0.25", "--batch-size", "4", "--fluency-n", "2", "--max-new-tokens", "8",
    ])
    acts = torch.load(out / "activations.pt")
    assert acts["acts"].shape == (36, 24, 1024) and acts["acts"].dtype == torch.float16
    assert len(acts["question_ids"]) == 36 and set(acts["template_ids"]) == {0, 1, 2}

    vec = torch.load(out / "vectors.pt")
    assert vec["v"].shape == (24, 4, 1024) and vec["scale"].shape == (24,) and vec["center"].shape == (24, 1024)
    assert vec["resid_norm"].shape == (24,) and (vec["resid_norm"] > 0).all()

    probe = json.loads((out / "probe.json").read_text())
    assert len(probe["accuracy"]) == 24 and len(probe["top_layers"]) == 4
    assert probe["n_test_prompts"] == 9 and probe["n_train_prompts"] == 27
    assert (out / "layer_sweep.png").stat().st_size > 1000

    rows = json.loads((out / "flip_table.json").read_text())
    assert {r["alpha"] for r in rows} == {0.0, 1.0, 4.0}
    assert {r["position_mode"] for r in rows} == {"answer", "question"}
    assert len({tuple(r["layers"]) for r in rows}) == 5  # 4 single layers + all top layers together
    # alpha=0 is one shared, unedited baseline (beliefs here are synthetic, so its flip rate is
    # chance-level rather than 0; on real stable questions it should be ~0).
    base = [r for r in rows if r["alpha"] == 0.0]
    assert len({(r["flip_rate"], r["belief_kept_rate"]) for r in base}) == 1
    assert all(r["mean_delta_ratio"] == 0.0 for r in base)
    assert all(r["n"] == 3 for r in rows)  # 3 held-out questions, template 0
    assert all(r["mean_delta_ratio"] > 0 for r in rows if r["alpha"] > 0)
    assert all(0.0 <= r["letter_mass"] <= 1.0 for r in rows)
    assert (out / "flip_table.csv").read_text().startswith("position_mode,layers,alpha,")

    fluency = [json.loads(l) for l in (out / "fluency.jsonl").read_text().splitlines()]
    assert len(fluency) == 2 * 2 and {f["alpha"] for f in fluency} == {1.0, 4.0}
    assert all({"response", "letter", "target", "belief", "flipped", "well_formed"} <= set(f) for f in fluency)
    assert all(f["response"].startswith("<final_answer>") for f in fluency)

    gate = json.loads((out / "gate1.json").read_text())
    assert set(gate) >= {"pass", "best", "fluent_parse_rate", "threshold", "generation_flip_rate_by_alpha",
                         "generation_flip_rate", "baseline_letter_mass"}
    assert gate["threshold"] == 0.7
    assert isinstance(gate["pass"], bool)
    for stage in ("collect", "fit", "causal"):
        assert (out / f"config_{stage}.json").exists()


def test_stages_run_separately(tmp_path):
    stable = tmp_path / "stable.jsonl"
    write_stable(stable, n=8)
    out = tmp_path / "p1"
    common = ["--stable", str(stable), "--out-dir", str(out), "--model", TINY, "--device", "cpu",
              "--dtype", "float32", "--test-fraction", "0.25", "--batch-size", "8", "--limit", "8"]
    main(["--stage", "collect", *common])
    assert (out / "activations.pt").exists() and not (out / "vectors.pt").exists()
    main(["--stage", "fit", *common])
    assert (out / "vectors.pt").exists() and not (out / "flip_table.json").exists()


def test_letter_scores_combine_space_variants():
    from transformers import AutoTokenizer

    from observer_interp.phase1 import combine_letter_logits, letter_token_ids

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B", revision="8f33b98937c6031bb49e713dee3e8e185aafd26f")
    ids = letter_token_ids(tok)
    assert len(ids) == 8 and len(set(ids)) == 8
    assert [tok.decode([i]) for i in ids] == ["A", "B", "C", "D", " A", " B", " C", " D"]
    # " B" carries the mass, "B" almost none: the combined score must pick B
    logits = torch.tensor([[0.0, -9.0, 0.0, 0.0, -1.0, 5.0, -1.0, -1.0]])
    combined = combine_letter_logits(logits)
    assert combined.shape == (1, 4) and combined.argmax(-1).item() == 1
    torch.testing.assert_close(combined[0, 1], torch.logsumexp(torch.tensor([-9.0, 5.0]), 0))

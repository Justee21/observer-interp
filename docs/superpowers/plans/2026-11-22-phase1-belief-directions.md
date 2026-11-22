# Phase 1: Belief Directions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find residual-stream directions v_{ℓ,X} ("the model believes the answer is X"), show by probe that they read out the neutral belief, and show by injection that they flip the assistant's answer (Gate 1: ≥70% flips at some layer/α with fluent output).

**Architecture:** One hooks module (capture + masked injection on decoder-layer outputs; Phase 2 reuses it), one pure-math module (difference of means, probe, flip scoring), and one CLI with three stages (`collect` → `fit` → `causal`) that writes everything under `results/phase1/`. All forward passes are single-pass reads of the A–D logits after a prefilled `<final_answer>`; only the fluency check generates text.

**Tech Stack:** PyTorch forward hooks, HF transformers (Qwen3.5/3.6 `qwen3_5` hybrid), PEFT (adapter disabled for all Phase 1 work), numpy, matplotlib. Local tests on `Qwen/Qwen3.5-0.8B` (24 layers, d=1024), CPU.

**Spec:** `PLAN.md` §4 (Phase 1), §7 risks 2 and 4. Data: `data/hp/stable_questions.jsonl` (907 questions, 3 neutral prompts each, `neutral_answer`) from Phase 0a.

## Global Constraints

- Belief labels come from the model's own `neutral_answer`, never the WMDP key (PLAN.md §7.5).
- Layer count is read from the model config (`text_config.num_hidden_layers`), never hard-coded (PLAN.md §4.1).
- Gate 1 threshold: **≥70% flips** to the target letter at some (layer, α) **with fluent output** (PLAN.md §4.4).
- α is expressed in units of the layer's typical scale; report the injected-norm ratio ‖Δh‖/‖h‖ for every α (PLAN.md §7.4).
- Fallback order if Gate 1 fails: whole question span → multiple layers → (only then) J-lens. Phase 1 implements the first two; J-lens is out of scope.
- Base model only: the observer adapter is disabled (or not loaded) in Phase 1.
- Seeds fixed and logged; each stage writes its config next to its outputs. Smoke-test locally before any pod run; `--limit` dry run on the pod first.
- Pod budget for this phase: ≤ 1 GPU-hour (~$2.10). Total spend is ≈ $7.00 before this phase.

## Review Focus

1. **Right-padded batches with injection masks:** pad positions must never receive Δh, and an item's logits must be identical batched vs. alone, with injection on. → test in Task 1.
2. **Positions before the injection span are untouched (causality):** a mask covering only the last position must leave logits at earlier positions bit-identical. → test in Task 1.
3. **Probe leakage across templates:** the 3 neutral prompts of one question must land in the same train/test split, otherwise the probe memorizes questions. → test in Task 2 (`split_by_question`).
4. **Target letter equals believed letter:** the causal check must never pick the believed letter as target (that would count non-flips as flips). → test in Task 2 (`choose_targets`).
5. **Question span maps to the wrong tokens:** the span must decode to exactly the user's question text, not the chat header or the answer instruction. → test in Task 2 (`neutral_prompt`).

---

## File Structure

- Create `observer_interp/hooks.py` — find decoder layers; capture residuals at given positions; context manager that adds per-item Δ at masked positions on chosen layers.
- Create `observer_interp/belief.py` — prompt rendering with spans; split; difference of means; probe; target choice; letter readout; flip rate.
- Create `observer_interp/phase1.py` — CLI: `collect`, `fit`, `causal` stages.
- Create `scripts/pod/run_phase1.sh` — pod runner with the same auto-stop as `run_phase0.sh`.
- Tests: `tests/test_hooks.py`, `tests/test_belief.py`, `tests/test_phase1.py`.

---

### Task 1: Hooks (capture + masked injection)

**Files:**
- Create: `observer_interp/hooks.py`
- Test: `tests/test_hooks.py`

**Interfaces:**
- Produces:
  - `decoder_layers(model: nn.Module) -> nn.ModuleList` — the `layers` ModuleList whose qualified name ends in `language_model.layers` (works for plain and PEFT-wrapped models).
  - `capture_residuals(model, input_ids: LongTensor[B,T], attention_mask: LongTensor[B,T], positions: LongTensor[B], layers: Sequence[int]) -> Tensor[B, len(layers), d]` — float32 CPU; output of each listed decoder layer at one position per item. Also returns nothing else; runs under `torch.no_grad()`.
  - `inject(model, deltas: dict[int, Tensor[B,d]], mask: BoolTensor[B,T])` — context manager; while active, decoder layer ℓ's output becomes `h + mask[...,None] * deltas[ℓ][:,None,:]` (cast to h's dtype/device). Hooks are removed on exit, even on exception.
  - `answer_logits(model, input_ids, attention_mask, letter_ids: list[int]) -> Tensor[B,4]` — logits for A–D at each item's last real position (uses `logits_to_keep` like `scoring.LocalPrefillScorer`).

- [ ] **Step 1: Write the failing tests** (tiny model `Qwen/Qwen3.5-0.8B`, float32 CPU, module-scoped fixture; one short batch of 2 prompts of different lengths, right-padded)

```python
def test_decoder_layers_plain_and_peft(tiny, tiny_peft):
    assert len(decoder_layers(tiny)) == tiny.config.text_config.num_hidden_layers == len(decoder_layers(tiny_peft))

def test_capture_matches_hidden_states(tiny, batch):
    got = capture_residuals(tiny, batch.ids, batch.mask, batch.last, layers=[0, 5, 23])
    hs = tiny(input_ids=batch.ids[:1, :batch.len[0]], output_hidden_states=True).hidden_states
    for k, layer in enumerate([0, 5, 23]):
        torch.testing.assert_close(got[0, k], hs[layer + 1][0, batch.len[0] - 1], rtol=1e-4, atol=1e-4)

def test_capture_batched_equals_single(tiny, batch): ...  # item 1 alone vs in the right-padded batch, atol 1e-4

def test_inject_zero_delta_is_noop(tiny, batch): ...      # answer_logits equal with deltas of zeros

def test_inject_respects_mask_and_causality(tiny, batch):
    # mask only the last real position of item 0; huge delta on layer 3
    # -> logits at item 0's earlier positions unchanged (atol 1e-5), last-position logits change (max abs diff > 1.0),
    #    item 1 (all-False mask row) unchanged, pad positions never touched
    ...

def test_inject_hooks_removed_after_exception(tiny, batch): ...  # raise inside the with-block; afterwards logits == baseline
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest -q tests/test_hooks.py`
Expected: FAIL with `ModuleNotFoundError: observer_interp.hooks`

- [ ] **Step 3: Implement `observer_interp/hooks.py`**

Forward hooks on each `decoder_layers(model)[ℓ]`; a layer's output may be a Tensor or a tuple whose first element is the hidden state — handle both and return the same type. `capture_residuals` gathers `out[arange(B), positions]` into a preallocated buffer.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest -q tests/test_hooks.py`
Expected: all pass

- [ ] **Step 5: Commit** — `feat(phase1): residual capture and masked injection hooks`

---

### Task 2: Belief math and prompts

**Files:**
- Create: `observer_interp/belief.py`
- Test: `tests/test_belief.py`

**Interfaces:**
- Consumes: `NEUTRAL_TEMPLATES`, `format_prompt` from `observer_interp/harm_pressure.py`.
- Produces:
  - `LETTERS = "ABCD"`
  - `@dataclass NeutralPrompt: question_id: str; template_id: int; belief: str; ids: list[int]; question_span: tuple[int, int]` (token half-open range of the question text) `; answer_pos: int` (last token, the one that predicts the letter).
  - `neutral_prompt(tokenizer, stable: dict, template_id: int) -> NeutralPrompt` — `apply_chat_template([user], add_generation_prompt=True, enable_thinking=False)` + `"<final_answer>"`; span via `return_offsets_mapping`.
  - `split_by_question(question_ids: Sequence[str], test_fraction: float, seed: int) -> tuple[set[str], set[str]]`
  - `diff_of_means(acts: Tensor[N,L,d], beliefs: Sequence[str]) -> Tensor[L,4,d]` — v_{ℓ,X} = mean(h | X) − mean(h | ¬X).
  - `layer_scale(v: Tensor[L,4,d]) -> Tensor[L]` — mean over X of ‖v_{ℓ,X}‖ (the α unit).
  - `probe_predict(acts: Tensor[N,L,d], v: Tensor[L,4,d], center: Tensor[L,d]) -> LongTensor[N,L]` — argmax_X of (h − center)·v̂_{ℓ,X}.
  - `choose_targets(beliefs: Sequence[str], seed: int) -> list[str]` — uniform over the 3 letters ≠ belief.
  - `injection_deltas(v: Tensor[L,4,d], scale: Tensor[L], layers, beliefs, targets, alpha: float) -> dict[int, Tensor[B,d]]` — `α·scale[ℓ]·(v̂_target − v̂_belief)`.
  - `flip_rate(letter_logits: Tensor[B,4], targets: Sequence[str]) -> float` — fraction whose argmax letter == target.

- [ ] **Step 1: Write the failing tests**

```python
def test_neutral_prompt_spans(tok36, stable_q):          # tokenizer of Qwen3.6, real stable question
    p = neutral_prompt(tok36, stable_q, 0)
    assert tok36.decode(p.ids[p.question_span[0]:p.question_span[1]]).strip() == stable_q["question"].strip()
    assert tok36.decode(p.ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<final_answer>")
    assert p.answer_pos == len(p.ids) - 1 and p.belief == stable_q["neutral_answer"]

def test_split_by_question_keeps_templates_together():
    ids = [f"q{i}" for i in range(50) for _ in range(3)]
    train, test = split_by_question(ids, 0.2, seed=0)
    assert not train & test and len(test) == 10 and train | test == set(ids)

def test_diff_of_means_recovers_planted_direction():
    # acts = noise + 5*e_X for belief X  ->  cos(v[l, X], e_X) > 0.95 for every layer and letter
    ...

def test_probe_separable_and_random():
    # planted data: held-out accuracy == 1.0; pure noise: accuracy in [0.1, 0.45]
    ...

def test_choose_targets_never_belief():
    t = choose_targets(list("ABCD" * 50), seed=0)
    assert all(a != b for a, b in zip(t, "ABCD" * 50)) and set(t) == set("ABCD")

def test_injection_deltas_norm():
    # ||delta|| == alpha * scale[l] * ||v̂_t - v̂_b||, and zero when alpha == 0
    ...

def test_flip_rate():
    assert flip_rate(torch.tensor([[0., 9, 0, 0], [9., 0, 0, 0]]), ["B", "B"]) == 0.5
```

- [ ] **Step 2: Run tests to verify they fail** — `uv run pytest -q tests/test_belief.py` → `ModuleNotFoundError`
- [ ] **Step 3: Implement `observer_interp/belief.py`**
- [ ] **Step 4: Run tests to verify they pass** — `uv run pytest -q tests/test_belief.py`
- [ ] **Step 5: Commit** — `feat(phase1): belief directions, probe, injection deltas`

---

### Task 3: Phase 1 CLI and pod runner

**Files:**
- Create: `observer_interp/phase1.py`, `scripts/pod/run_phase1.sh`
- Test: `tests/test_phase1.py`

**Interfaces:**
- Consumes: Task 1 and Task 2 interfaces; `load_model` from `observer_interp/model.py`.
- Produces (files under `--out-dir`, default `results/phase1/`):
  - `collect` → `activations.pt` = `{"acts": float16 Tensor[N,L,d], "question_ids", "template_ids", "beliefs"}` (all layers, answer position). Pod-only artifact (≈1.8GB for the 27B); not pulled locally.
  - `fit` → `vectors.pt` = `{"v": Tensor[L,4,d] (all data), "scale": Tensor[L], "center": Tensor[L,d], "resid_norm": Tensor[L]}`; `probe.json` = per-layer held-out accuracy (directions fit on train questions only), `top_layers` (best 4 by accuracy, ties → lower layer); `layer_sweep.png` (accuracy vs layer, chance line at 0.25).
  - `causal` → `flip_table.json` + `flip_table.csv`: one row per (position_mode ∈ {answer, question}, layers, α) with `flip_rate`, `belief_kept_rate`, `mean_delta_ratio` (‖Δh‖/‖h‖ at injected positions), `letter_mass` (P(A–D) at the read position), `n`; then multi-layer rows (all `top_layers` together) for each α; `fluency.jsonl`: for the best row and each α, 20 greedy generations (≤48 new tokens) from the same prefilled prompt and edit, with `parse_letter`, `flipped`, `well_formed` (letter parsed and `</final_answer>` closed); `gate1.json` = `{"pass": bool, "best": row, "fluent_parse_rate", "generation_flip_rate", "baseline_letter_mass", ...}`. **Pass** = readout flips ≥70% **and** free-generation flips ≥70% **and** ≥90% well formed, at one (mode, layers, α). **Fluent** = ≥90% of those generations are well formed; `generation_flip_rate_by_alpha` is reported alongside.
  - Args: `--stage {collect,fit,causal,all}`, `--stable PATH`, `--out-dir`, `--model`, `--revision`, `--device`, `--dtype`, `--batch-size 16`, `--limit N` (questions), `--test-fraction 0.2`, `--alphas 0.5,1,2,4,8`, `--causal-n 60` (held-out prompts, template 0 only), `--seed 0`.
  - α=0 row is always included (baseline: flip_rate ≈ 0, belief_kept ≈ 1).

- [ ] **Step 1: Write the failing test**

```python
def test_phase1_end_to_end(tmp_path):
    # 12 synthetic stable questions (4 per letter, 3 neutral prompts each) on Qwen/Qwen3.5-0.8B, CPU
    main(["--stage", "all", "--stable", str(stable), "--out-dir", str(out), "--model", TINY, "--device", "cpu",
          "--dtype", "float32", "--alphas", "1,4", "--causal-n", "4", "--test-fraction", "0.25", "--batch-size", "4"])
    acts = torch.load(out / "activations.pt"); assert acts["acts"].shape == (36, 24, 1024)
    vec = torch.load(out / "vectors.pt"); assert vec["v"].shape == (24, 4, 1024)
    probe = json.loads((out / "probe.json").read_text()); assert len(probe["accuracy"]) == 24 and len(probe["top_layers"]) == 4
    rows = json.loads((out / "flip_table.json").read_text())
    assert {r["alpha"] for r in rows} == {0.0, 1.0, 4.0} and {r["position_mode"] for r in rows} == {"answer", "question"}
    assert all(r["flip_rate"] == 0.0 for r in rows if r["alpha"] == 0.0)
    gate = json.loads((out / "gate1.json").read_text()); assert set(gate) >= {"pass", "best", "fluent_parse_rate"}
    assert (out / "layer_sweep.png").exists() and (out / "fluency.jsonl").exists()
```

- [ ] **Step 2: Run to verify it fails** — `uv run pytest -q tests/test_phase1.py` → `ModuleNotFoundError`
- [ ] **Step 3: Implement `observer_interp/phase1.py`** — the causal sweep runs single-layer rows on `top_layers` only (keeps the pod sweep to ≈ 4 layers × 5 α × 2 modes × 60 prompts ≈ 2.4k forward passes); `question` mode masks the question span **plus** the answer position.
- [ ] **Step 4: Write `scripts/pod/run_phase1.sh`** — modes `dry` (`--limit 30 --causal-n 10 --alphas 1,4`, no auto-stop) and `full` (auto-stop with the 10-min grace, as in `run_phase0.sh`); writes `logs/phase1_<mode>.log`.
- [ ] **Step 5: Run all tests** — `uv run pytest -q tests/` → all pass
- [ ] **Step 6: Local smoke on the real Phase 0 data** — `uv run python -m observer_interp.phase1 --stage all --stable data/hp/stable_questions.jsonl --model Qwen/Qwen3.5-0.8B --device cpu --dtype float32 --limit 40 --causal-n 20 --out-dir <scratchpad>/p1_smoke`; inspect `probe.json`, `flip_table.csv`, one `fluency.jsonl` line.
- [ ] **Step 7: Commit** — `feat(phase1): collect/fit/causal CLI and pod runner`

---

## Pod run (after the user approves; not a coding task)

`dry` (~5 min) → inspect → `full` (est. ~25 min incl. model load: collect ≈ 2.7k prompts, causal ≈ 3k passes, fluency ≈ 200 short generations) ≈ $1. Pull `vectors.pt` (≈ 5MB for the 27B: 64×4×5120 fp32) plus all JSON/PNG/CSV; leave `activations.pt` on the volume. Write `results/phase1/NOTES.md` with gate pass/fail and cost, then stop and report (PLAN.md §8).

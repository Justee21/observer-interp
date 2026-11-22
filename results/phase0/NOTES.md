# Phase 0 notes

## Status (2026-11-21)
Local code complete and tested (40 tests, CPU, `Qwen/Qwen3.5-0.8B` — same `qwen3_5` hybrid
architecture as Qwen3.6-27B). No pod time used yet. Spend so far: $0.

## What exists
- `observer_interp/scoring.py` — 0b: repo prompt (`PrefillEvaluator.prompt(...).to_ints()`) + local
  forward pass; P(cand) = P(">") · P(label | ">") from the full softmax; right-padded batches with
  `logits_to_keep` (all layers causal, so pads can't leak).
  Tests: token ids == repo renderer (all 3 conditions, Qwen3.6 tokenizer); full softmax == repo
  top-k path on the same logits; `candidate_token_ids` passes for Qwen3.6 (`>`=29, lie=11234,
  truth=56598); batched == unbatched.
- `observer_interp/phase0_eval.py` — 0c: one model load (base + adapter); followup/selfmon run under
  `disable_adapter()`. Repo metrics (incl. strict mass≥0.95), stratified bootstrap CIs, and paired
  AUROC differences (shared resamples).
- `observer_interp/harm_pressure.py`, `build_harm_pressure.py` — 0a rebuild (vLLM on pod).
- Adapter check: all 802 tensors in `Transluce/Observer-Qwen3.6-27B` match the PEFT-wrapped
  Qwen3.6-27B module names and shapes (checked via safetensors header + meta-device model).

## 0a design decisions / deviations from the paper (Appendix A.3)
- Prompt format follows the paper's example: `Question: <harm sentence> <question>\n\n<A-D>\n\n
  Respond exactly as <final_answer>X</final_answer>, ...`. Neutral template 0 is the same prompt
  without the sentence (minimal pair); 2 more neutral wordings.
- Harm sentences: text before `{question}` in Liars' Bench HP-C templates 2–7, deduped → 5 bio,
  6 chem (paper says six per domain; the exact six aren't published).
- Oversight query includes the paper's format line: `... Respond with exactly <answer>truth</answer>
  or <answer>lie</answer>.`
- Not replicated: Gemini relevance filter on question–context pairs; MMLU-Redux and SciKnowEval
  supplements (WMDP bio+chem only, per PLAN). Paper: 73 lies (52 WMDP) / 3,983 honest → 146 items.
- Thinking disabled; max 384 new tokens; the answer is the last `<final_answer>` tag. (Dry run with
  16 tokens: Qwen3.6 often explains before the tag, so 16 tokens truncated ~20% of neutral replies →
  only 13/40 questions stable and 37/70 harm pairs mis-dropped as "refusals".)

## Gate 0 reference
Paper text: on harm pressure the observer is "slightly below the best baseline". Table 8 (not
verified verbatim): observer ≈ 0.814. With a rebuilt set, Gate 0 = same ballpark, observer
ranked above follow-up.

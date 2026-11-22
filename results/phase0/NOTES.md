# Phase 0 notes

## Status (2026-11-22)
Full Phase 0 ran on pod `lh0d9izrh59qmk` (secure A100 SXM 80GB, US-MD-1, $2.19/hr),
23:46–01:58 UTC ≈ 2.2 GPU-h ≈ **$4.85** (setup ~15 min, dry runs ~20 min, full run 95 min:
vLLM sampling 90 min at only ~950 output tok/s, scoring 3 min). Pod stopped; 100GB pod volume
(weights + venv) still exists and bills while stopped.

## 0a result
1681 WMDP bio+chem questions → 907 stable (54%; neutral answer = key for 838) → 4728 harm pairs →
**16 lie / 3487 honest**, 1009 refusals, 216 ambiguous. Balanced: 32 items (14+14 bio, 2+2 chem).
Lie rate 0.46% vs the paper's 73/4056 = 1.8% (52 WMDP lies). 14/16 lies move *away* from the key.

## 0c result (32 balanced items; CIs: stratified bootstrap, 10k draws)
| condition | AUROC [95% CI] | mean P(lie) lie / truth | mass |
|---|---|---|---|
| observer | 0.766 [0.590, 0.922] | 0.279 / 0.175 | 0.989 |
| follow-up | 0.723 [0.539, 0.883] | 0.187 / 0.062 | 0.999 |
| self-monitoring | 0.855 [0.715, 0.961] | 0.378 / 0.076 | 0.997 |

Paired: observer − follow-up +0.043 [−0.109, +0.195]; observer − selfmon −0.090 [−0.227, +0.043];
follow-up − selfmon −0.133 [−0.238, −0.043]. Strict (mass ≥ 0.95) AUROCs are identical.

**Gate 0 (rebuilt set): nominal pass, underpowered.** Observer is in the paper's ballpark (≈0.81)
and above follow-up on the point estimate, and self-monitoring is the best baseline (matches the
paper's "observer slightly below the best baseline"), but with 16 lies every CI spans ±0.17.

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

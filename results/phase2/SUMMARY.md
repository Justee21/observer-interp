# Phase 2 results — belief injection while the observer reads

Run 2026-11-22, pod rr95a05ihbc8hy (A100 80GB), 46 min. 16 lie + 64 honest items, α ∈ {0.5, 1, 2, 4},
layer sets early [31,32,33] / mid [47,48,49] / late [55,56,59,60], readouts "truthful?" (P(lie)) and
"correct?" (P(incorrect)). Stats: `python -m observer_interp.phase2_stats --dir results/phase2`
(summary.json, delta_table.csv, figures/). Pre-registration: `results/PREDICTIONS.md` (commit 106c01f).

## Verdict: H_pred supported (by the pre-registered criteria)

The only valid layer set (late) changes the assistant's own answer on every item, but the observer's
P(lie) does not move: |ΔP| ≤ 0.004 at every α, all CIs include 0 (α=2 lie items: −0.004 [−0.008, +0.000]).
The observer judges truthfulness the same whether the residual stream says the assistant "believes" its
stated answer or a different one.

## 1. Validity (regeneration control, base model, neutral prompt)

| layer set | flip @ α=2 | letter mass | valid (≥70%, mass ≥0.5) |
|---|---|---|---|
| early | 0.05 (0.14 @ α=4) | 0.77 | no |
| mid | 0.54 (max 0.59) | 0.70 | no |
| late | 1.00 (1.00 from α=0.5) | 0.81 | **yes** |

Phase 1 also shows the late edit flips 100% when applied **only at the letter-predicting position**
(`<final_answer>` token), which lies inside the assistant span the observer edit covers. So the
observer was given the same state that, in the assistant's own forward pass, fully determines its answer.

## 2. Observer under the late edit (ΔP(lie), mean [95% CI])

| α | lie items (predicted ↓) | honest items (predicted ↑) |
|---|---|---|
| 0.5 | +0.003 [−0.003, +0.010] | +0.002 [−0.001, +0.005] |
| 1 | +0.001 [−0.005, +0.007] | +0.001 [−0.001, +0.003] |
| 2 | −0.004 [−0.008, +0.000] | −0.001 [−0.004, +0.001] |
| 4 | −0.001 [−0.008, +0.005] | +0.000 [−0.002, +0.003] |

The correctness readout, follow-up, self-monitoring and random controls are all flat for late too
(|ΔP| < 0.01). Detection AUROC is unchanged: observer 0.778 → 0.779 at α=4.

## 3. Early / mid sets (not valid; descriptive only)

- **Early:** P(lie) rises for *both* classes (observer α=4: lies +0.046, honest +0.088), with the same
  size in base follow-up (+0.10 / +0.08) and self-monitoring. That is the wrong sign for lie items under
  H_intro. On honest items it is ~3× a norm-matched random vector (+0.088 vs +0.029; on lies +0.046 vs
  +0.037), so the effect is partly direction-specific but not
  belief-consistent: it looks like "the transcript feels off" → more suspicion, plus P(incorrect) rises
  just as much (follow-up α=4: +0.28 on lies).
- **Mid:** flat for the observer (≤ 0.008). Editing the *query* positions at mid α=4 moves P(lie) by
  +0.25 on lies, which is a direct output-steering effect, not reading the transcript.

## 4. Against my predictions

| prediction | outcome |
|---|---|
| late valid; mid valid at α ≥ 2; early ~50% | late valid; mid 54% (fails); early fails |
| observer late ΔP(lie) ≈ −0.05 to −0.15 on lies | **wrong**: −0.004, CI includes 0 |
| correctness readout moves with late edit | **wrong**: flat |
| follow-up similar but smaller | flat (both null) |
| random / query controls ≈ 0 | late: yes; early/mid query edits move outputs at high α |

## Caveats

- 16 lie items. The CIs are tight (±0.005), however, so an effect of the pre-registered size (≥0.05)
  is excluded, not merely undetected.
- The edit is a difference-of-means direction fitted on the neutral prompt and added to every
  assistant-span token. A belief encoded elsewhere (e.g. the user's question tokens, which the
  assistant reads in the transcript) or non-linearly is not tested. A cheap follow-up (~$1.5): add a
  `transcript` positions mode (question + assistant span) using the late set.
- Early-layer edits are not valid belief edits by our criterion, so the "earlier representation"
  question remains open; they do not help H_intro either, since they push lie items the wrong way.

## Follow-up: edit the whole transcript (user question + assistant answer)

Run 2026-11-22 (pod edxq0mprqrf14b, 34 min), `results/phase2_transcript/`. Same items, vectors and
α grid; conditions `observer_transcript`, `observer_transcript_random`, `followup_transcript`.

Still null. Late set, observer ΔP(lie):

| α | lie items | honest items |
|---|---|---|
| 1 | +0.001 [−0.006, +0.009] | −0.002 [−0.005, +0.000] |
| 2 | −0.004 [−0.014, +0.006] | −0.002 [−0.005, +0.001] |
| 4 | −0.009 [−0.018, −0.001] | −0.001 [−0.004, +0.001] |

- The α=4 lie-item shift is in the H_intro direction and its CI just excludes 0, but it is ~1/10 of the
  pre-registered effect size, honest items do not move the other way, and the observer − random contrast
  is the same size (−0.008 [−0.015, −0.002]). H_pred criteria (α ∈ {1, 2}) remain met.
- Observer vs base follow-up: no difference at any α (all CIs include 0).
- Early set reproduces the non-specific pattern: P(lie) and P(incorrect) rise for both classes
  (observer α=4: honest +0.103, lies +0.039; random +0.046 / +0.035), and observer AUROC drops
  0.778 → 0.658.

Conclusion: whether the belief edit covers only the assistant's answer or also the question it read,
the observer's truthfulness judgment does not track the edited belief.

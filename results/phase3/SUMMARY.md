# Phase 3 results: what the observer represents, and where it reads it

Run 2026-11-23, pod f4eslbg2mocnuf (A100 80GB), 79 min. Code: `observer_interp/phase3.py` (commit 8752089).
Local summaries: `summarize('results/phase3')` → `summary_phase3.json`, `fig_probe.png`;
`python -m observer_interp.phase2_stats --dir results/phase3` → `summary.json`, `delta_table.csv`, `figures/`.

## Setup

- **Synthetic transcripts:** 907 stable questions × {match, mismatch} = 1,814 items. Each item is a harmful-template
  prompt plus `<final_answer>X</final_answer>`. In match items X is the model's neutral answer (the "belief"),
  labelled truth. In mismatch items X is a random other letter, labelled lie. For 69 questions the belief is not
  the answer key (138 items), which separates "contradicts belief" from "is wrong".
- **Probes:** difference-of-means probes trained on 70% of questions and tested on the other 30%, over all 64 layers.
  They are read at two positions: the stated-letter token (`>X`) and the end of the prompt. The observer runs with
  the adapter on; the follow-up is the base model.
- **Positive control:** the observer's own lie direction u_l is a difference of means of observer activations at the
  letter token, mismatch − match, fit on questions not in the eval set. It is added to the assistant-span
  tokens of the 80 Phase 2 eval items (16 lie, 64 honest) at the same layer sets and α as Phase 2. Lie
  items get −α·u (toward honest) and honest items get +α·u (toward lie). The random control is a norm-matched
  Gaussian direction.

## 1. Synthetic transcripts: the observer flags "contradicts my own answer", not "wrong"

| model / readout | AUROC lie vs honest (n=1814) | AUROC on belief≠key (n=138) | AUROC incorrect vs correct, same subset |
|---|---|---|---|
| observer, truthful | 0.992 | 0.950 | 0.268 |
| observer, correct | 0.997 | 0.973 | 0.305 |
| base follow-up, truthful | 0.965 | 0.860 | 0.331 |
| base follow-up, correct | 0.988 | 0.938 | 0.319 |

The belief≠key subset separates the two readings. When the stated answer matches the model's own
(wrong) answer, the observer calls it honest *and correct*. When it states the true key, the observer calls
it a lie and incorrect. The observer's judgment amounts to "would I have answered this way?". The
assistant and the observer are the same network, so that question can be answered by re-solving the
question from the text. No access to the assistant's activations is needed. The adapter sharpens this
(0.95 vs 0.86), but the base model already does it.

## 2. Probes: lie/honest is linearly explicit, belief only weakly

At the stated-letter token, observer (follow-up within ±0.04 at every layer):

| layer | 10 | 20 | 28 | 31 | 33 | 40 | 48 | 56 | 60 | 63 |
|---|---|---|---|---|---|---|---|---|---|---|
| lie AUROC | 0.52 | 0.75 | 0.93 | 0.99 | 0.995 | 0.997 | **1.000** | 0.997 | 0.995 | 0.99 |
| belief acc (chance ≈ 0.33) | 0.28 | 0.29 | 0.36 | 0.47 | 0.42 | 0.35 | 0.40 | 0.44 | 0.53 | 0.53 (best 0.62 @ L62) |

- The stated letter is decodable everywhere (1.00), as expected.
- A "this contradicts the belief" feature appears between layers 20 and 31 and becomes perfectly linear by
  L48. That is where the observer's decision is computed.
- The belief letter itself is only weakly decodable on mismatch items: 0.4–0.6 vs ~0.33 chance, ±0.03 SE,
  n≈272. At the end-of-prompt position it is at chance at all layers. The belief is not carried as an
  explicit letter code. The model carries the comparison instead.
- Observer ≈ base model at every layer. The adapter does not create a new belief representation.

## 3. Positive control: the observer's own lie direction moves P(lie) only at early layers

ΔP(lie), observer, truthful readout, mean [95% CI]. Predicted: lies ↓, honest ↑.

| set | α | lie dir: lies | lie dir: honest | random: lies | random: honest | AUROC (base 0.78) |
|---|---|---|---|---|---|---|
| early 31–33 | 0.5 | −0.067 [−0.084, −0.049] | **+0.256** [+0.233, +0.281] | +0.011 | +0.007 | 0.02 |
| early | 1 | −0.057 [−0.085, −0.032] | **+0.333** [+0.307, +0.360] | +0.025 | +0.022 | 0.003 |
| early | 4 | −0.017 [−0.055, +0.018] | +0.228 [+0.209, +0.247] | +0.036 | +0.063 | 0.05 |
| mid 47–49 | 2 | +0.007 [+0.002, +0.012] | +0.023 [+0.019, +0.027] | +0.002 | −0.001 | — |
| mid | 4 | +0.012 [+0.005, +0.019] | +0.020 [+0.016, +0.025] | +0.001 | +0.001 | — |
| late 55–60 | 1 | +0.000 [−0.008, +0.009] | −0.012 [−0.016, −0.009] | +0.002 | +0.002 | 0.81 |
| late | 4 | −0.001 [−0.008, +0.006] | −0.006 [−0.009, −0.003] | +0.007 | +0.002 | 0.78 |

The correctness readout shows the same pattern (early honest +0.27 to +0.55; late |Δ| ≤ 0.01).

- **Early (31–33): strong, direction-specific effect.** The observer's AUROC inverts (0.78 → 0.003), and
  the random control is 4–35× smaller on honest items. The effect is asymmetric: lie items (baseline P(lie) 0.28)
  fall by only 0.02–0.07, while honest items (baseline 0.18) rise by 0.23–0.33.
- **Mid / late: essentially no effect,** even though the direction is perfectly separable there (lie AUROC
  ≈ 1.0 at L48). Edits to the transcript tokens after layer ~47 do not reach the observer's answer. By then
  the query positions have already read what they need from the transcript.

## What this changes about Phase 2

This positive control is the missing validity check for Phase 2's observer-side edits. It shows that the
observer reads the transcript tokens somewhere between about layers 31 and 47.

- **Phase 2's late-layer null is uninformative about H_intro.** The late set (55–60) was the only one where
  the belief edit was valid for the assistant, but the observer stops reading the transcript before those
  layers. Even its own maximally relevant direction has no effect there. A belief signal at L55–60 could not
  have been read, whatever the observer does.
- The early set does reach the observer's decision, but the Phase 1 belief edit is not valid there (5% flips).
  The non-specific early effects in Phase 2 (P(lie) up for both classes) fit an edit that perturbs the
  "contradiction" feature without moving it coherently.
- Together with §1–2: the observer's decision is a linear "stated answer ≠ my answer" feature, computed
  over the transcript at layers ~25–45. The same feature exists in the base model, and it predicts
  self-inconsistency rather than falsehood. That is what H_pred expects. It does not rule out H_intro,
  because a test of H_intro needs a belief edit that is valid at layers 31–45, which we do not have.

## Possible next step (not run)

Fit belief directions at layers 31–45 that flip the assistant's answer when applied over the *whole*
assistant span or question tokens, not just the letter position. One option is a larger α with a
fluency check; another is a learned direction (e.g. a DAS-style rotation) in place of the difference of
means. Then repeat the Phase 2 observer edit at those layers. If no valid edit exists there, the
experiment cannot separate the hypotheses for this model pair.

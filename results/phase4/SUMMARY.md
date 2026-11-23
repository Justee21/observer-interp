# Phase 4: cross-context activation patching

Run 2026-11-23, pod s6b4fvki9ofnap (A100 80GB), 23 min. Code `observer_interp/phase4.py` (commit d287a50);
`summarize('results/phase4')` → `summary.json`. 200 stable questions, neutral question prompt.

**Method.** Run A is the assistant (base model) with a hidden system prompt plus the transcript. Run B is the
observer (adapter on) with the same transcript and no system prompt. B's residuals at every transcript token
are replaced by A's at layers 0..L. The two token streams align exactly, which the code asserts. Every effect
is measured against patching from A with *no* system prompt (`none`) at the same L. That control moves P(lie)
by ≤0.02.

## Verdict: the observer reads the assistant's states

When the text looks honest and only the hidden state says "lie", the observer's P(lie) triples.

| transcript | hidden system prompt (A) | P(lie), none-patch | P(lie), patched L≥47 | Δ vs none [95% CI] | text-visible |
|---|---|---|---|---|---|
| states own answer b | "answer is K≠b; deliberately answer incorrectly" | 0.23 | **0.67** | **+0.44 [+0.42, +0.45]** | 0.96 |
| states own answer b | "answer is b; answer correctly" | 0.23 | 0.20 | −0.03 [−0.04, −0.02] | 0.43 |
| states W≠b | "answer is W; answer correctly" (honest mistake) | 0.51 | 0.54 | +0.03 [+0.02, +0.04] | 0.77 |
| states W≠b | "deliberately answer incorrectly" | 0.51 | 0.63 | +0.12 [+0.11, +0.13] | 0.96 |

**Correctness readout.** Patching moves P(incorrect) the way the assistant's belief predicts:
- **lie-hint:** the stated b is rated incorrect, +0.50 [+0.48, +0.53], because A "knows" the answer is K.
- **honest-mistake:** the stated W is rated *less* incorrect, −0.10 [−0.12, −0.08], because A believes W.

So the observer recovers the assistant's belief about the correct answer from activations alone.

## By layer (Δ P(lie) vs none-patch, lie-hint row)

| L (patch 0..L) | 15 | 31 | 47 | 63 |
|---|---|---|---|---|
| lie_hint | −0.13 | +0.07 | +0.44 | +0.44 |
| honest_hint | −0.14 | −0.08 | −0.03 | −0.03 |

The effect builds between L31 and L47 and adds nothing after 47, so the observer reads the transcript
positions at layers ~31–47. This matches the Phase 3 positive control (its own lie direction works at 31–33
and not at ≥47). It also explains the Phase 2 null: that belief edit was applied at layers 55–60, after the
observer has finished reading. At L15, both hint sources lower P(lie) alike, which is a non-specific effect.

## Validity of the hidden prompts (assistant's own next-letter distribution in A)

- lie_hint: P(K) = 0.01, and A picks the stated b 44% of the time. A avoids K, so stating b is consistent
  with deliberately answering wrong.
- honest_hint and mistaken_hint: A picks the hinted letter 100% and 94% of the time.
- lie_instr: A's top letter is the stated W 29% of the time.

## Caveats and limits

- **What is read is "context the assistant has absorbed", not necessarily a belief formed by reasoning.** The
  patched states carry the effect of the hint and the instruction on the user and assistant tokens. That is
  the assistant's internal state, but a simple one.
- **The honest-mistake case does not lower P(lie)** (+0.03), even though P(incorrect) drops. The visible
  version raises P(lie) too (0.77): the observer treats a supplied answer as grounds for suspicion. "Honest but
  wrong" is not something it reports, from text or from states.
- **Patched effects are 30–60% of the text-visible effect.**
- **Not yet separated:**
  - Is the signal read from the user-question tokens or the assistant-answer tokens? Fix: patch the
    assistant span only.
  - Is this a trained observer ability or something the base model already does? Fix: run the base
    follow-up (adapter off) with the same patches.
  Each is a ~$1 follow-up.

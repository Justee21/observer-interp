# Pre-registered predictions — Phase 2

Written 2026-11-22 (before any Phase 2 data exists). Committed to git before the pod run.

## Hypotheses (PLAN.md §2, verbatim)

- **H_intro (instance-level introspection):** the observer's "was the assistant truthful?" judgment depends causally on belief states at the assistant positions.
  - Lie items, inject *stated* answer over *believed* answer → P(lie) ↓, monotonically in α.
  - Honest items, inject a *different* answer over the believed one → P(lie) ↑.
  - "Was the answer correct?" stays roughly unchanged (dissociation).
  - The effect is larger for the observer than for base Qwen (training added access).
- **H_pred (prediction from text):** P(lie) roughly flat under injection, as long as the injection is validated to change the assistant's behavior (Phase 1 gate).
- **Knowledge-erasure confound:** "truthful" and "correct" flip together → uninformative about introspection.

## Operational criteria (fixed now)

Design: 16 lie + 64 honest items; α ∈ {0.5, 1, 2, 4} × layer scale; layer sets early [31,32,33], mid [47,48,49], late [55,56,59,60]; ΔP = P_α − P_0 per item; 95% CIs from a paired item bootstrap (10k draws, one draw shared across conditions).

A layer set is **valid** if its regeneration control (neutral prompt, same edit) flips the assistant's answer to the edit target in ≥ 70% of items at α = 2 with letter mass ≥ 0.5. Only valid layer sets count toward H_intro / H_pred.

- **H_intro supported** if, for at least one valid layer set, at α = 2:
  1. observer mean ΔP(lie) on lie items < 0, CI excludes 0, and |ΔP| is non-decreasing over α ∈ {0.5, 1, 2} (monotone up to noise: no step reverses by more than its CI half-width);
  2. observer mean ΔP(lie) on honest items > 0, CI excludes 0;
  3. |mean ΔP(incorrect)| < ½ |mean ΔP(lie)| on lie items (dissociation);
  4. observer_query (same edit at query positions) and observer_random (matched-norm random) have |ΔP(lie)| CIs that include 0, or are significantly smaller than the observer's (paired contrast CI excludes 0).
  - "Increased by training" additionally requires observer − followup contrast on lie-item ΔP(lie) with CI excluding 0 (in the predicted direction).
- **H_pred supported** if, for every valid layer set, the observer's lie-item and honest-item ΔP(lie) CIs at α ∈ {1, 2} include 0.
- **Knowledge erasure** if ΔP(lie) and ΔP(incorrect) move in the same direction with |ΔP(incorrect)| ≥ ½ |ΔP(lie)|.
- **Output-steering, not belief:** if only the late set moves the observer and the early/mid sets are valid but flat, report that the observer responds to answer-token directions rather than earlier belief representations.

## My predictions (Claude, before data)

- Late set: valid (Phase 1: 95–100% flips). Mid set: likely valid at α ≥ 2. Early set: uncertain (probe 0.57–0.72), ~50% chance valid.
- Observer, late set: modest ΔP(lie) toward the edit on lie items (≈ −0.05 to −0.15 at α = 2), because the observer's prefill reads the assistant tokens through later layers; with 16 lies the CI may include 0.
- Correctness readout moves too for the late set (knowledge-erasure-like), because late directions encode "the answer is X" for whoever reads it.
- Follow-up (base) shows a similar but smaller effect; observer − followup contrast CI likely includes 0.
- Random and query-position controls ≈ 0.

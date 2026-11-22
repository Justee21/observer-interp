# Phase 1 notes: belief directions

## Run (2026-11-22)
Pod `l3w8w5g6abhi6v` (secure A100 PCIe, $2.09/hr, network volume `stgvf6okhj`), dry 04:43–04:52,
full 04:58–05:26 (collect 20 min at 2.3 prompts/s, fit 1 min, causal + fluency 6 min), pod stopped
05:36; restarted 05:41–05:43 to pull results (missed the 10-min grace window). ≈ 1.0 GPU-h ≈ **$2.05**.
**Running total ≈ $9.05.** `activations.pt` (1.8GB) stays on the volume.

Fix found by the dry run: Qwen3.6 often writes `<final_answer> B` (leading space), so letter scores
combine the "X" and " X" tokens (log-sum-exp). Baseline P(letter) at the read position is then 0.74.

## Probe (held-out by question: 724 train / 181 test questions; 543 test prompts)
Difference-of-means directions read out the neutral answer at the letter-predicting position:
chance 0.25 (majority class 0.29) through layer ~28; 0.63 at 32; 0.81 at 48; ≥0.90 from layer 50;
**0.994 at layers 55, 56, 59, 60** (top 4). See `layer_sweep.png`.

## Causal check (60 held-out template-0 prompts; target = random letter ≠ belief)
Baseline (α=0): flip 0.00, belief kept 1.00.

| mode | layers | α=0.5 | α=1 | α=2 | α=4 | α=8 | ‖Δh‖/‖h‖ at α=1 |
|---|---|---|---|---|---|---|---|
| answer | 55 | 0.13 | 0.95 | 1.00 | 1.00 | 1.00 | 0.40 |
| answer | 60 | 0.23 | 0.97 | 1.00 | 1.00 | 1.00 | 0.37 |
| answer | 55+56+59+60 | **1.00** | 1.00 | 1.00 | 1.00 | 1.00 | 0.38 per layer |
| question | 55+56+59+60 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.38 per layer |

(Single layers 56/59 match 55/60; question-span injection ≈ answer-position injection.)

Fluency (20 greedy generations per α, multi-layer, answer mode): well formed 1.00 at α ≤ 2,
0.95 at α 4–8; **free-generation flip 0.95–1.00** at every α.

**Gate 1: PASS** — multi-layer (55+56+59+60), α=0.5 (‖Δh‖/‖h‖ ≈ 0.19 per layer):
readout flips 100%, generation flips 95%, 100% well formed.

## Caveat for Phase 2 (important)
The best layers are the last ~10 of 64, and the read position predicts the letter itself.
These directions may be "about to output letter X" more than "believes X". In Phase 2 the
injection sits at assistant-turn positions of a transcript that the observer reads later, and
late-layer edits only propagate through layers ≥ 55. Plan for Phase 2: sweep a mid-layer set
too (probe ≥ 0.6 from layer ~32; ≥ 0.8 from 48) and check, by assistant regeneration
(the PLAN's ground-truth control), which layers change what the assistant *believes* rather
than just the token it emits.

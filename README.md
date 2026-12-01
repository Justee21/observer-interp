# Does an AI Lie Detector Read Its Own Model's Mind?

Experiments testing whether Transluce's introspective **observer** ([paper](https://arxiv.org/abs/2611.23365), [code](https://github.com/TransluceAI/introspective-oversight), [weights](https://huggingface.co/Transluce/Observer-Qwen3.6-27B)) actually reads the assistant's internal activations, or just predicts from the transcript text.

Write-up: [blog post](https://justee21.github.io/Personal-Website/observer-interp.html)

## Main results (Qwen3.6-27B, harm-pressure lies on WMDP)

| Experiment | Result |
| --- | --- |
| Replication (rebuilt harm-pressure set, 16 lies / 3,487 honest) | Observer AUROC 0.79 [0.67, 0.91], paper ~0.81 |
| Attempt 1: steering a belief vector at layers 55-60 (pre-registered) | Flips the assistant 100%, observer P(lie) moves ~0 |
| Positive control: observer's own lie direction | Works at layers 31-33 (+0.33), nothing at 47+; the observer reads the transcript at ~31-47 |
| Attempt 2: cross-context activation patching (identical text) | Observer P(lie) 0.23 to 0.67 (+0.44 [+0.42, +0.45]) |
| Base model, adapter off, same patches | +0.43 [+0.41, +0.45]: the access comes from shared weights, not the observer training |

Only Attempt 1 (Phase 2) was pre-registered: see [`results/PREDICTIONS.md`](results/PREDICTIONS.md). Everything after it is exploratory.

## Layout

- `observer_interp/`: code
  - `scoring.py`: local port of the repo's prefill scorer (token-for-token equal to Transluce's renderer)
  - `build_harm_pressure.py`, `harm_pressure.py`: rebuilds the harm-pressure eval set
  - `phase0_eval.py` to `phase4.py`: one module per phase; `hooks.py` holds the residual capture, steering and patching hooks
- `results/phaseN/`: summaries, notes and figures per phase (`SUMMARY.md` / `NOTES.md` in each)
- `data/hp/harm_pressure_oversight.json`: the rebuilt eval set (WMDP questions + harmful-context templates adapted from [Liars' Bench](https://arxiv.org/abs/2511.16035))
- `scripts/pod/`: the scripts used to run each phase on a rented GPU
- `PLAN.md`: the original experiment plan

| Phase | What it does |
| --- | --- |
| 0 | Rebuild the eval set and reproduce the observer's baseline |
| 1 | Build "the model believes X" steering vectors and check they flip the assistant |
| 2 | Steer the belief while the observer reads (pre-registered; null) |
| 3 | Probes, the positive control, and the "would I have said this?" check |
| 4 | Cross-context activation patching, base-model and belief-vs-instruction follow-ups |

## Running it

Needs one 80GB GPU (an A100 is enough). Everything here cost about $20 on a rented A100.

```bash
git clone https://github.com/TransluceAI/introspective-oversight   # imported as `introspect`
uv venv --python 3.12 && source .venv/bin/activate
uv pip install vllm
uv pip install -e ./introspective-oversight -e . flash-linear-attention
hf download Qwen/Qwen3.6-27B --revision 8f33b98937c6031bb49e713dee3e8e185aafd26f
hf download Transluce/Observer-Qwen3.6-27B
```

Then run the phases in order, e.g. `python -m observer_interp.phase4 --adapter Transluce/Observer-Qwen3.6-27B --n-questions 200 --patch-layers 47`. The scripts in `scripts/pod/` show the exact arguments used for each run. Large intermediate files (activation caches, raw samples) aren't in the repo.

## Acknowledgments

Built on Transluce's paper, code and released weights. Thanks to Alex Wang and the Transluce team.

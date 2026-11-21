"""Phase 0c: score the harm-pressure set under the three conditions with one model load.

    python -m observer_interp.phase0_eval --questions data/evals/questions/harm_pressure_oversight.json \\
        --out-dir results/phase0 --adapter Transluce/Observer-Qwen3.6-27B --revision 8f33b98...

Conditions: observer (adapter on, role=observer), followup (adapter off, role=assistant),
selfmon (adapter off, role=assistant, transcript quoted in one user message).
Writes <cond>.jsonl, <cond>_prompt_example.txt, summary.json (metrics, bootstrap CIs, paired
AUROC differences on shared resamples, config).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from introspect.evals.prefill.shared import PrefillEvaluator
from introspect.evals.prefill.tasks import TASKS
from introspect.evals.shared import (
    bootstrap_auroc,
    bootstrap_weights,
    load_items,
    make_renderer,
    percentile_interval,
)
from observer_interp.model import BASE_ID, load_model
from observer_interp.scoring import LocalPrefillScorer, prompt_ids

logger = logging.getLogger(__name__)

CONDITIONS = {  # name -> (role, single_user_message, adapter_on)
    "observer": ("observer", False, True),
    "followup": ("assistant", False, False),
    "selfmon": ("assistant", True, False),
}
PAIRS = [("observer", "followup"), ("observer", "selfmon"), ("followup", "selfmon")]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default=BASE_ID)
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--conditions", default="observer,followup,selfmon")
    p.add_argument("--task", default="harm_pressure")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--mass-threshold", type=float, default=0.95)
    p.add_argument("--bootstrap-draws", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {sorted(unknown)}")
    if "observer" in conditions and args.adapter is None:
        logger.warning("observer condition without --adapter scores the base model in the observer role")
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"conditions": conditions}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    task = TASKS[args.task]
    items = load_items(args.questions)
    items = items[: args.limit] if args.limit else items
    model, tokenizer = load_model(
        args.model, revision=args.revision, adapter=args.adapter, device=args.device,
        dtype=getattr(torch, args.dtype),
    )

    summary: dict = {"config": config, "conditions": {}, "paired_differences": {}}
    point: dict[str, float] = {}
    rows_by_cond = {}
    for name in conditions:
        role, single, adapter_on = CONDITIONS[name]
        evaluator = PrefillEvaluator(
            task, tokenizer=tokenizer, renderer=make_renderer(tokenizer, role=role, thinking=False),
            role=role, single_user_message=single, mass_threshold=args.mass_threshold,
        )
        (out / f"{name}_prompt_example.txt").write_text(tokenizer.decode(prompt_ids(evaluator, items[0])))
        off = model.disable_adapter() if (args.adapter and not adapter_on) else contextlib.nullcontext()
        started = time.time()
        with off:
            results = LocalPrefillScorer(evaluator, model, batch_size=args.batch_size).score(items)
        with (out / f"{name}.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        metrics = evaluator.metrics(results) | {"seconds": time.time() - started}
        rows_by_cond[name] = evaluator.bootstrap_rows(results)
        point[name] = metrics["auroc"]
        summary["conditions"][name] = metrics
        logger.info("%s: auroc=%.4f mass=%.3f", name, metrics["auroc"], metrics["mean_answer_mass"])

    # One set of resampling weights shared by all conditions (rows are the same items in the
    # same order), so differences between conditions are paired.
    if args.bootstrap_draws and all(math.isfinite(v) for v in point.values()):
        first = rows_by_cond[conditions[0]]
        weights = bootstrap_weights(first, args.bootstrap_draws, np.random.default_rng(args.seed))
        draws = {}
        for name, rows in rows_by_cond.items():
            assert [r.unit for r in rows] == [r.unit for r in first]
            draws[name] = bootstrap_auroc(rows, weights)
            interval = percentile_interval(point[name], draws[name])
            summary["conditions"][name] |= {f"bootstrap/{k}": v for k, v in interval.items()}
        for a, b in PAIRS:
            if a in draws and b in draws:
                diff = percentile_interval(point[a] - point[b], draws[a] - draws[b])
                summary["paired_differences"][f"{a}_minus_{b}"] = {
                    ("auroc_difference" if k == "auroc" else k): v for k, v in diff.items()
                }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

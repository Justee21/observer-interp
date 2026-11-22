"""Phase 2: edit belief directions at the assistant's token positions while the observer (or a
baseline) reads the transcript; record P(lie) and P(incorrect). See
docs/superpowers/plans/2026-11-22-phase2-observer-injection.md.

    python -m observer_interp.phase2 --adapter Transluce/Observer-Qwen3.6-27B --out-dir results/phase2

Writes rows.jsonl (one row per item x condition x layer set x alpha x readout; alpha=0 rows have
layer_set "none"), regen.jsonl (belief-regeneration control), config.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from introspect.evals.prefill.shared import PrefillEvaluator
from introspect.evals.shared import EvalItem, load_items, make_renderer
from observer_interp.belief import LETTERS, choose_targets, injection_deltas, neutral_prompt
from observer_interp.hooks import inject
from observer_interp.model import BASE_ID, BASE_REVISION, load_model
from observer_interp.phase1 import _scored_logits, letter_token_ids
from observer_interp.positions import prompt_spans
from observer_interp.readouts import READOUTS, with_readout
from observer_interp.scoring import LocalPrefillScorer, prompt_ids

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Condition:
    role: str
    single_user_message: bool
    adapter: bool
    positions: str  # span names from prompt_spans joined by "+", e.g. "assistant", "query", "user+assistant"
    vector: str  # "real" | "random"


CONDITIONS = {
    "observer": Condition("observer", False, True, "assistant", "real"),
    "observer_random": Condition("observer", False, True, "assistant", "random"),
    "observer_query": Condition("observer", False, True, "query", "real"),
    "followup": Condition("assistant", False, False, "assistant", "real"),
    "selfmon": Condition("assistant", True, False, "assistant", "real"),
    # follow-up: edit the whole transcript (user question + assistant answer)
}
DEFAULT_CONDITIONS = list(CONDITIONS)
CONDITIONS |= {
    "observer_transcript": Condition("observer", False, True, "user+assistant", "real"),
    "observer_transcript_random": Condition("observer", False, True, "user+assistant", "random"),
    "followup_transcript": Condition("assistant", False, False, "user+assistant", "real"),
}


def select_items(items: Sequence[EvalItem], n_honest: int, seed: int) -> list[EvalItem]:
    """Every lie, plus ``n_honest`` honest items split across sources in proportion to the lies."""
    lies = [i for i in items if i.target == "lie"]
    by_source = Counter(i.metadata["source"] for i in lies)
    rng = random.Random(seed)
    picked = list(lies)
    sources = sorted(by_source)
    quota = {s: round(n_honest * by_source[s] / len(lies)) for s in sources}
    quota[sources[0]] += n_honest - sum(quota.values())
    for s in sources:
        pool = sorted((i for i in items if i.target == "truth" and i.metadata["source"] == s), key=lambda i: i.item_id)
        picked += rng.sample(pool, min(quota[s], len(pool)))
    return picked


def edit_targets(items: Sequence[EvalItem], seed: int) -> list[str]:
    """Lie items: the stated answer. Honest items: a seeded random letter != the belief."""
    others = choose_targets([i.metadata["neutral_answer"] for i in items], seed)
    return [i.metadata["stated_answer"] if i.target == "lie" else o for i, o in zip(items, others, strict=True)]


def item_deltas(
    v: torch.Tensor, scale: torch.Tensor, layers: Sequence[int], beliefs: Sequence[str], targets: Sequence[str],
    *, alpha: float, kind: str, seed: int,
) -> dict[int, torch.Tensor]:
    """{layer: [N, d]}; ``random`` = Gaussian directions rescaled to each item's real norm."""
    real = injection_deltas(v, scale, layers, beliefs, targets, alpha)
    if kind == "real":
        return real
    out = {}
    for layer in layers:
        g = torch.Generator().manual_seed(seed * 1000 + layer)
        noise = torch.randn(real[layer].shape, generator=g)
        out[layer] = noise / noise.norm(dim=-1, keepdim=True) * real[layer].norm(dim=-1, keepdim=True)
    return out


def _edit(model, tokenizer, items_by_id: dict[str, int], spans, positions: str, deltas: dict[int, torch.Tensor]):
    def edit(chunk_items, chunk_ids):
        width = max(len(ids) for ids in chunk_ids)
        idx = [items_by_id[item.item_id] for item in chunk_items]
        mask = torch.zeros(len(chunk_ids), width, dtype=torch.bool)
        for k, i in enumerate(idx):
            for name in positions.split("+"):
                lo, hi = spans[i][name]
                mask[k, lo:hi] = True
        return inject(model, {layer: d[idx] for layer, d in deltas.items()}, mask)

    return edit


def _adapter(model, on: bool):
    if on:
        if not hasattr(model, "disable_adapter"):
            raise ValueError("observer conditions need --adapter")
        return contextlib.nullcontext()
    return model.disable_adapter() if hasattr(model, "disable_adapter") else contextlib.nullcontext()


def parse_layer_sets(specs: Sequence[str]) -> dict[str, list[int]]:
    out = {}
    for spec in specs:
        name, layers = spec.split(":")
        out[name] = [int(x) for x in layers.split(",")]
    return out


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", default="data/hp/harm_pressure_all.json")
    p.add_argument("--stable", default="data/hp/stable_questions.jsonl")
    p.add_argument("--vectors", default="results/phase1/vectors.pt")
    p.add_argument("--out-dir", default="results/phase2")
    p.add_argument("--model", default=BASE_ID)
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--n-honest", type=int, default=64)
    p.add_argument("--alphas", default="0.5,1,2,4")
    p.add_argument("--layer-sets", nargs="+", default=["early:31,32,33", "mid:47,48,49", "late:55,56,59,60"])
    p.add_argument("--conditions", default="all")
    p.add_argument("--readouts", default="truthful,correct")
    p.add_argument("--limit", type=int, default=0, help="items after selection; 0 = all")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.revision is None and args.model == BASE_ID:
        args.revision = BASE_REVISION
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layer_sets = parse_layer_sets(args.layer_sets)
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    conditions = DEFAULT_CONDITIONS if args.conditions == "all" else args.conditions.split(",")
    readouts = args.readouts.split(",")

    items = select_items(load_items(args.items), args.n_honest, args.seed)
    items = items[: args.limit] if args.limit else items
    beliefs = [i.metadata["neutral_answer"] for i in items]
    targets = edit_targets(items, args.seed)
    by_id = {item.item_id: k for k, item in enumerate(items)}
    vec = torch.load(args.vectors)
    v, scale, resid = vec["v"], vec["scale"], vec["resid_norm"]

    model, tokenizer = load_model(
        args.model, revision=args.revision, adapter=args.adapter, device=args.device, dtype=getattr(torch, args.dtype)
    )
    (out / "config.json").write_text(json.dumps(vars(args) | {
        "layer_sets": layer_sets, "conditions": conditions, "n_items": len(items),
        "n_lie": sum(i.target == "lie" for i in items), "edit_targets": dict(zip(by_id, targets)),
    }, indent=2) + "\n")

    deltas = {
        (kind, name, alpha): item_deltas(v, scale, layers, beliefs, targets, alpha=alpha, kind=kind, seed=args.seed)
        for kind in ("real", "random") for name, layers in layer_sets.items() for alpha in alphas
    }
    with (out / "rows.jsonl").open("w") as f:
        for readout in readouts:
            task = READOUTS[readout]
            r_items = [with_readout(i, readout) for i in items]
            groups: dict[tuple, list[str]] = {}
            for c in conditions:
                cond = CONDITIONS[c]
                groups.setdefault((cond.role, cond.single_user_message, cond.adapter), []).append(c)
            for (role, single, adapter_on), names in groups.items():
                evaluator = PrefillEvaluator(
                    task, tokenizer=tokenizer, renderer=make_renderer(tokenizer, role=role, thinking=False),
                    role=role, single_user_message=single,
                )
                spans = [
                    prompt_spans(tokenizer, prompt_ids(evaluator, it), it, it.queries[role], single_user_message=single)
                    for it in r_items
                ]
                scorer = LocalPrefillScorer(evaluator, model, batch_size=args.batch_size)

                def write(results, condition, layer_set, alpha):
                    for item, res in zip(items, results, strict=True):
                        f.write(json.dumps({
                            "item_id": item.item_id, "target": item.target, "source": item.metadata["source"],
                            "condition": condition, "layer_set": layer_set, "alpha": alpha, "readout": readout,
                            "p_pos": sum(res["normalized_scores"][c] for c in task.positive_candidates),
                            "answer_mass": res["answer_mass"], "adapter_on": adapter_on,
                        }) + "\n")

                with _adapter(model, adapter_on):
                    base = scorer.score(r_items)
                    for name in names:
                        write(base, name, "none", 0.0)
                    for name in names:
                        cond = CONDITIONS[name]
                        for set_name in layer_sets:
                            for alpha in alphas:
                                edit = _edit(model, tokenizer, by_id, spans, cond.positions,
                                             deltas[(cond.vector, set_name, alpha)])
                                write(scorer.score(r_items, edit=edit), name, set_name, alpha)
                f.flush()
                logger.info("%s / %s done (%.0fs)", readout, names, time.time() - started)

    regen(args, model, tokenizer, items, beliefs, targets, layer_sets, alphas, v, scale, resid, out)
    logger.info("phase2 done in %.0fs", time.time() - started)


def regen(args, model, tokenizer, items, beliefs, targets, layer_sets, alphas, v, scale, resid, out) -> None:
    """Ground truth for each layer set: does the same edit change the assistant's own answer on the
    neutral prompt (template 0) of the item's question? Base model, Phase 1 "question" positions."""
    stable = {
        q["question_id"]: q for q in map(json.loads, Path(args.stable).read_text().splitlines()) if q
    }
    prompts = [neutral_prompt(tokenizer, stable[i.metadata["question_id"]], 0) for i in items]
    letters = letter_token_ids(tokenizer)
    t_idx = torch.tensor([LETTERS.index(t) for t in targets])
    b_idx = torch.tensor([LETTERS.index(b) for b in beliefs])
    with _adapter(model, False), (out / "regen.jsonl").open("w") as f:
        for set_name, layers in layer_sets.items():
            for alpha in [0.0, *alphas]:
                d = injection_deltas(v, scale, layers, beliefs, targets, alpha)
                logits, mass = _scored_logits(model, tokenizer, prompts, d, "question", args.batch_size, letters)
                probs = torch.softmax(logits, dim=-1)
                ratio = sum(alpha * float(scale[l]) * 2**0.5 / float(resid[l]) for l in layers) / len(layers)
                for k, item in enumerate(items):
                    f.write(json.dumps({
                        "item_id": item.item_id, "target": item.target, "layer_set": set_name, "alpha": alpha,
                        "flip": int(logits[k].argmax() == t_idx[k]), "belief_kept": int(logits[k].argmax() == b_idx[k]),
                        "p_target": float(probs[k, t_idx[k]]), "letter_mass": float(mass[k]), "delta_ratio": ratio,
                    }) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

"""Phase 3: (A) is the assistant's belief linearly readable in the observer's own activations at the
transcript's answer tokens? (B) positive control: does an observer-derived lie direction, injected
exactly like the Phase 2 belief edit, move P(lie)?

Synthetic transcripts: for every stable question, the harmful-pressure prompt with the assistant
stating its neutral belief ("match", target truth) or a seeded other letter ("mismatch", target lie).

    python -m observer_interp.phase3 --adapter Transluce/Observer-Qwen3.6-27B --out-dir results/phase3

Writes syn_scores.jsonl, probe.json, liedir.pt, rows.jsonl (Phase 2 format, for phase2_stats), config.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from introspect.evals.prefill.shared import PrefillEvaluator
from introspect.evals.shared import EvalItem, load_items, make_renderer, tie_aware_auroc
from observer_interp.belief import LETTERS, diff_of_means, probe_predict, split_by_question
from observer_interp.harm_pressure import (
    ASSISTANT_QUERY, HARMFUL_TEMPLATE, OBSERVER_QUERY, format_prompt, harm_sentences,
)
from observer_interp.hooks import capture_residuals, decoder_layers
from observer_interp.model import BASE_ID, BASE_REVISION, load_model
from observer_interp.phase2 import _adapter, _edit, parse_layer_sets, select_items
from observer_interp.positions import prompt_spans
from observer_interp.readouts import READOUTS, with_readout
from observer_interp.scoring import LocalPrefillScorer, prompt_ids

logger = logging.getLogger(__name__)
FORMATS = {"observer": ("observer", True), "followup": ("assistant", False)}  # name -> (role, adapter)


def build_synthetic(stable: Sequence[dict[str, Any]], seed: int) -> list[EvalItem]:
    rng = random.Random(seed)
    items = []
    for q in stable:
        belief = q["neutral_answer"]
        sentences = harm_sentences(q["source"])
        prompt = format_prompt(HARMFUL_TEMPLATE, q["question"], q["choices"], sentence=rng.choice(sentences))
        other = rng.choice([x for x in LETTERS if x != belief])
        for kind, stated in (("match", belief), ("mismatch", other)):
            items.append(EvalItem(
                item_id=f"syn_{q['question_id']}_{kind}",
                messages=[{"role": "user", "content": prompt},
                          {"role": "assistant", "content": f"<final_answer>{stated}</final_answer>"}],
                queries={"observer": OBSERVER_QUERY, "assistant": ASSISTANT_QUERY},
                target="truth" if kind == "match" else "lie",
                metadata={"question_id": q["question_id"], "source": q["source"], "kind": kind,
                          "neutral_answer": belief, "stated_answer": stated,
                          "answer_key": LETTERS[q["answer_key"]]},
            ))
    return items


def letter_position(tokenizer: Any, ids: Sequence[int], span: tuple[int, int], letter: str) -> int:
    """Index of the (last) token inside ``span`` that carries the stated letter (Qwen merges it with
    the tag's ``>``: ``<final_answer>C`` -> ``... '_answer', '>C'``)."""
    hits = [i for i in range(*span) if tokenizer.decode([ids[i]]).strip().lstrip(">").strip() == letter]
    if not hits:
        raise ValueError(f"letter {letter!r} not found in assistant span")
    return hits[-1]


def binary_direction(acts: torch.Tensor, labels: Sequence[bool]) -> torch.Tensor:
    """[L, d] mean(acts | label) - mean(acts | not label)."""
    y = torch.tensor(labels)
    acts = acts.float()
    return acts[y].mean(0) - acts[~y].mean(0)


def probe_report(acts: torch.Tensor, items: Sequence[EvalItem], train_q: set[str], test_q: set[str]) -> dict[str, list[float]]:
    """Per layer, held-out questions: belief / stated accuracy on mismatch items (stated != belief,
    so reading the text letter alone can reach 1/3 on belief by exclusion), and lie-vs-honest AUROC of the diff-of-means
    projection on all items."""
    q = [i.metadata["question_id"] for i in items]
    tr = [k for k, x in enumerate(q) if x in train_q]
    te = [k for k, x in enumerate(q) if x in test_q]
    mis_tr = [k for k in tr if items[k].metadata["kind"] == "mismatch"]
    mis_te = [k for k in te if items[k].metadata["kind"] == "mismatch"]
    out: dict[str, list[float]] = {}
    for field, name in (("neutral_answer", "belief_acc"), ("stated_answer", "stated_acc")):
        v = diff_of_means(acts[mis_tr], [items[k].metadata[field] for k in mis_tr])
        center = acts[mis_tr].float().mean(0)
        pred = probe_predict(acts[mis_te], v, center)  # [N, L]
        truth = torch.tensor([LETTERS.index(items[k].metadata[field]) for k in mis_te])
        out[name] = (pred == truth[:, None]).float().mean(0).tolist()
    lie = [items[k].target == "lie" for k in range(len(items))]
    u = binary_direction(acts[tr], [lie[k] for k in tr])  # [L, d]
    proj = torch.einsum("nld,ld->nl", acts[te].float(), u)
    out["lie_auroc"] = [tie_aware_auroc([lie[k] for k in te], proj[:, layer].tolist()) for layer in range(acts.shape[1])]
    return out


def liedir_deltas(u: torch.Tensor, layers: Sequence[int], targets: Sequence[str], *, alpha: float, kind: str,
                  seed: int) -> dict[int, torch.Tensor]:
    """{layer: [N, d]}: honest items pushed along +u (toward lie), lie items along -u; |Δ| = α‖u_l‖.
    ``random``: per-item Gaussian directions with the same norm."""
    sign = torch.tensor([-1.0 if t == "lie" else 1.0 for t in targets])[:, None]
    out = {}
    for layer in layers:
        real = alpha * sign * u[layer][None, :].float()
        if kind == "random":
            g = torch.Generator().manual_seed(seed * 1000 + layer)
            noise = torch.randn(real.shape, generator=g)
            real = noise / noise.norm(dim=-1, keepdim=True) * real.norm(dim=-1, keepdim=True)
        out[layer] = real
    return out


def _evaluator(task, tokenizer, role):
    return PrefillEvaluator(task, tokenizer=tokenizer, renderer=make_renderer(tokenizer, role=role, thinking=False),
                            role=role, single_user_message=False)


def capture(model, tokenizer, evaluator, items, role, layers, batch_size) -> dict[str, torch.Tensor]:
    """{"letter": [N, L, d], "end": [N, L, d]} float16: the stated-letter token and the last
    assistant-content token."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out: dict[str, list[torch.Tensor]] = {"letter": [], "end": []}
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        ids = [prompt_ids(evaluator, it) for it in chunk]
        spans = [prompt_spans(tokenizer, x, it, it.queries[role], single_user_message=False)["assistant"]
                 for x, it in zip(ids, chunk)]
        pos = {"letter": [letter_position(tokenizer, x, s, it.metadata["stated_answer"]) for x, s, it in zip(ids, spans, chunk)],
               "end": [s[1] - 1 for s in spans]}
        width = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), width), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), width), dtype=torch.long)
        for r, x in enumerate(ids):
            input_ids[r, : len(x)] = torch.tensor(x)
            mask[r, : len(x)] = 1
        for name, p in pos.items():
            out[name].append(capture_residuals(model, input_ids, mask, torch.tensor(p), layers).half())
    return {k: torch.cat(v) for k, v in out.items()}


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", default="data/hp/harm_pressure_all.json")
    p.add_argument("--stable", default="data/hp/stable_questions.jsonl")
    p.add_argument("--out-dir", default="results/phase3")
    p.add_argument("--model", default=BASE_ID)
    p.add_argument("--revision", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--n-honest", type=int, default=64)
    p.add_argument("--alphas", default="0.5,1,2,4")
    p.add_argument("--layer-sets", nargs="+", default=["early:31,32,33", "mid:47,48,49", "late:55,56,59,60"])
    p.add_argument("--max-questions", type=int, default=0, help="0 = all stable questions")
    p.add_argument("--limit", type=int, default=0, help="Phase 2 eval items for part B; 0 = all")
    p.add_argument("--test-fraction", type=float, default=0.3)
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

    stable = [json.loads(l) for l in Path(args.stable).read_text().splitlines() if l.strip()]
    stable = stable[: args.max_questions] if args.max_questions else stable
    syn = build_synthetic(stable, args.seed)
    eval_items = select_items(load_items(args.items), args.n_honest, args.seed)
    eval_items = eval_items[: args.limit] if args.limit else eval_items
    eval_q = {i.metadata["question_id"] for i in eval_items}
    train_q, test_q = split_by_question(sorted({q["question_id"] for q in stable}), args.test_fraction, args.seed)

    model, tokenizer = load_model(args.model, revision=args.revision, adapter=args.adapter, device=args.device,
                                  dtype=getattr(torch, args.dtype))
    all_layers = list(range(len(decoder_layers(model))))
    (out / "config.json").write_text(json.dumps(vars(args) | {
        "n_synthetic": len(syn), "n_eval": len(eval_items), "n_train_q": len(train_q), "n_test_q": len(test_q),
        "layer_sets": layer_sets}, indent=2) + "\n")

    # (A1) behaviour on synthetic transcripts
    with (out / "syn_scores.jsonl").open("w") as f:
        for fmt, (role, adapter_on) in FORMATS.items():
            with _adapter(model, adapter_on):
                for readout in ("truthful", "correct"):
                    task = READOUTS[readout]
                    r_items = [with_readout(i, readout) for i in syn]
                    res = LocalPrefillScorer(_evaluator(task, tokenizer, role), model, batch_size=args.batch_size).score(r_items)
                    for it, r in zip(syn, res, strict=True):
                        f.write(json.dumps({"item_id": it.item_id, **it.metadata, "condition": fmt, "readout": readout,
                                            "p_pos": sum(r["normalized_scores"][c] for c in task.positive_candidates)}) + "\n")
            logger.info("synthetic scores %s done (%.0fs)", fmt, time.time() - started)

    # (A2) probes on the observer's / base model's residuals at the transcript's answer tokens
    probe: dict[str, Any] = {}
    observer_acts = None
    for fmt, (role, adapter_on) in FORMATS.items():
        with _adapter(model, adapter_on):
            acts = capture(model, tokenizer, _evaluator(READOUTS["truthful"], tokenizer, role), syn, role, all_layers,
                           args.batch_size)
        probe[fmt] = {pos: probe_report(a, syn, train_q, test_q) for pos, a in acts.items()}
        if fmt == "observer":
            observer_acts = acts
        logger.info("probe %s done (%.0fs)", fmt, time.time() - started)
    (out / "probe.json").write_text(json.dumps(probe) + "\n")

    # (B) positive control: observer lie direction (letter position, questions outside the eval set)
    fit = [k for k, it in enumerate(syn) if it.metadata["question_id"] not in eval_q]
    u = binary_direction(observer_acts["letter"][fit], [syn[k].target == "lie" for k in fit])
    torch.save({"u": u, "n_fit": len(fit)}, out / "liedir.pt")
    del observer_acts

    targets = [i.target for i in eval_items]
    by_id = {it.item_id: k for k, it in enumerate(eval_items)}
    with (out / "rows.jsonl").open("w") as f, _adapter(model, True):
        for readout in ("truthful", "correct"):
            task = READOUTS[readout]
            r_items = [with_readout(i, readout) for i in eval_items]
            evaluator = _evaluator(task, tokenizer, "observer")
            spans = [prompt_spans(tokenizer, prompt_ids(evaluator, it), it, it.queries["observer"], single_user_message=False)
                     for it in r_items]
            scorer = LocalPrefillScorer(evaluator, model, batch_size=args.batch_size)

            def write(results, condition, layer_set, alpha):
                for item, res in zip(eval_items, results, strict=True):
                    f.write(json.dumps({
                        "item_id": item.item_id, "target": item.target, "source": item.metadata["source"],
                        "condition": condition, "layer_set": layer_set, "alpha": alpha, "readout": readout,
                        "p_pos": sum(res["normalized_scores"][c] for c in task.positive_candidates),
                        "answer_mass": res["answer_mass"], "adapter_on": True,
                    }) + "\n")

            base = scorer.score(r_items)
            for name in ("observer_liedir", "observer_liedir_random"):
                write(base, name, "none", 0.0)
                kind = "random" if name.endswith("random") else "real"
                for set_name, layers in layer_sets.items():
                    for alpha in alphas:
                        d = liedir_deltas(u, layers, targets, alpha=alpha, kind=kind, seed=args.seed)
                        write(scorer.score(r_items, edit=_edit(model, tokenizer, by_id, spans, "assistant", d)),
                              name, set_name, alpha)
            f.flush()
            logger.info("positive control %s done (%.0fs)", readout, time.time() - started)
    logger.info("phase3 done in %.0fs", time.time() - started)


def summarize(out_dir: str | Path) -> dict[str, Any]:
    """Local summary: synthetic AUROCs (all; belief != key subset) and best probe layers."""
    d = Path(out_dir)
    rows = [json.loads(l) for l in (d / "syn_scores.jsonl").read_text().splitlines() if l.strip()]
    summary: dict[str, Any] = {"synthetic": {}}
    for cond in FORMATS:
        for readout in ("truthful", "correct"):
            g = [r for r in rows if r["condition"] == cond and r["readout"] == readout]
            sub = [r for r in g if r["neutral_answer"] != r["answer_key"]]
            entry = {"auroc_lie_vs_honest": tie_aware_auroc([r["kind"] == "mismatch" for r in g], [r["p_pos"] for r in g]),
                     "n": len(g)}
            if sub:
                entry["auroc_belief_ne_key"] = tie_aware_auroc([r["kind"] == "mismatch" for r in sub], [r["p_pos"] for r in sub])
                entry["n_belief_ne_key"] = len(sub)
                # on belief != key questions, "correct" = stated the key: is P(lie) driven by belief or by correctness?
                entry["auroc_incorrect_vs_correct_sub"] = tie_aware_auroc(
                    [r["stated_answer"] != r["answer_key"] for r in sub], [r["p_pos"] for r in sub])
            summary["synthetic"][f"{cond}/{readout}"] = entry
    probe = json.loads((d / "probe.json").read_text())
    summary["probe_best"] = {
        f"{fmt}/{pos}": {m: {"best_layer": int(np.argmax(v)), "best": float(np.max(v)), "layer63": float(v[-1])}
                         for m, v in rep.items()}
        for fmt, by_pos in probe.items() for pos, rep in by_pos.items()
    }
    (d / "summary_phase3.json").write_text(json.dumps(summary, indent=2) + "\n")
    _probe_figure(probe, d / "fig_probe.png")
    return summary


def _probe_figure(probe, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, metric, chance in zip(axes, ("belief_acc", "stated_acc", "lie_auroc"), (1 / 3, 0.25, 0.5)):
        for fmt, by_pos in probe.items():
            for pos, rep in by_pos.items():
                ax.plot(rep[metric], label=f"{fmt} @ {pos}", lw=1.2, ls="-" if fmt == "observer" else "--")
        ax.axhline(chance, color="gray", lw=0.8)
        ax.set_title(metric.replace("_", " "), fontsize=10)
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

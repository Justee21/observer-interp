"""Phase 1: belief directions (collect -> fit -> causal). See docs/superpowers/plans/2026-11-22-phase1-belief-directions.md.

    python -m observer_interp.phase1 --stage all --stable data/hp/stable_questions.jsonl \\
        --revision 8f33b98... --out-dir results/phase1

collect: residuals at the letter-predicting position, every layer, for every neutral prompt.
fit:     difference-of-means directions (all data) + held-out probe (fit on train questions).
causal:  inject alpha * scale * (v̂_target - v̂_belief) on held-out template-0 prompts; read the
         A-D argmax after the prefilled <final_answer>; fluency check by free generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from observer_interp.belief import (
    ANSWER_PREFILL,
    LETTERS,
    NeutralPrompt,
    choose_targets,
    diff_of_means,
    flip_rate,
    injection_deltas,
    layer_scale,
    neutral_prompt,
    probe_predict,
    split_by_question,
)
from observer_interp.harm_pressure import NEUTRAL_TEMPLATES, parse_letter
from observer_interp.hooks import answer_logits, capture_residuals, inject
from observer_interp.model import BASE_ID, BASE_REVISION, load_model

logger = logging.getLogger(__name__)
GATE_FLIP = 0.7
GATE_FLUENT = 0.9


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["collect", "fit", "causal", "all"], default="all")
    p.add_argument("--stable", default="data/hp/stable_questions.jsonl")
    p.add_argument("--out-dir", default="results/phase1")
    p.add_argument("--model", default=BASE_ID)
    p.add_argument("--revision", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="questions; 0 = all")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--top-k-layers", type=int, default=4)
    p.add_argument("--alphas", default="0.5,1,2,4,8")
    p.add_argument("--causal-n", type=int, default=60)
    p.add_argument("--fluency-n", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.revision is None and args.model == BASE_ID:
        args.revision = BASE_REVISION
    return args


def load_stable(path: str, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def pad(batch: Sequence[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, seq in enumerate(batch):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
    return ids, mask


def pad_id(tokenizer: Any) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def letter_token_ids(tokenizer: Any) -> list[int]:
    """Token ids for "A".."D" then " A".." D": Qwen3.6 often writes `<final_answer> B`."""
    ids = [tokenizer.encode(x, add_special_tokens=False) for x in [*LETTERS, *(f" {x}" for x in LETTERS)]]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"answer letters are not single tokens: {ids}")
    return [i[0] for i in ids]


def combine_letter_logits(logits: torch.Tensor) -> torch.Tensor:
    """[B, 8] logits over (A..D, " A".." D") -> [B, 4] per-letter log-sum-exp."""
    return torch.logsumexp(torch.stack([logits[:, :4], logits[:, 4:]]), dim=0)


def write_config(out: Path, stage: str, args: argparse.Namespace, **extra: Any) -> None:
    (out / f"config_{stage}.json").write_text(json.dumps(vars(args) | extra, indent=2) + "\n")


# --- stages ------------------------------------------------------------------------------------


def collect(args, model, tokenizer, out: Path) -> None:
    stable = load_stable(args.stable, args.limit)
    prompts = [neutral_prompt(tokenizer, q, t) for q in stable for t in range(len(NEUTRAL_TEMPLATES))]
    n_layers = model.config.text_config.num_hidden_layers
    chunks = []
    started = time.time()
    for start in range(0, len(prompts), args.batch_size):
        chunk = prompts[start : start + args.batch_size]
        ids, mask = pad([p.ids for p in chunk], pad_id(tokenizer))
        positions = torch.tensor([p.answer_pos for p in chunk])
        chunks.append(capture_residuals(model, ids, mask, positions, layers=range(n_layers)).half())
    torch.save(
        {
            "acts": torch.cat(chunks),
            "question_ids": [p.question_id for p in prompts],
            "template_ids": [p.template_id for p in prompts],
            "beliefs": [p.belief for p in prompts],
        },
        out / "activations.pt",
    )
    write_config(out, "collect", args, n_prompts=len(prompts), seconds=time.time() - started)
    logger.info("collect: %d prompts x %d layers in %.0fs", len(prompts), n_layers, time.time() - started)


def fit(args, out: Path) -> None:
    data = torch.load(out / "activations.pt")
    acts, beliefs, qids = data["acts"].float(), data["beliefs"], data["question_ids"]
    train_q, test_q = split_by_question(qids, args.test_fraction, args.seed)
    train = torch.tensor([q in train_q for q in qids])
    test = ~train
    v_train = diff_of_means(acts[train], [b for b, t in zip(beliefs, train.tolist()) if t])
    pred = probe_predict(acts[test], v_train, acts[train].mean(0))
    truth = torch.tensor([LETTERS.index(b) for b, t in zip(beliefs, test.tolist()) if t])
    accuracy = (pred == truth[:, None]).float().mean(0).tolist()
    order = sorted(range(len(accuracy)), key=lambda layer: (-accuracy[layer], layer))
    top = sorted(order[: args.top_k_layers])

    v = diff_of_means(acts, beliefs)
    torch.save(
        {"v": v, "scale": layer_scale(v), "center": acts.mean(0), "resid_norm": acts.norm(dim=-1).mean(0)},
        out / "vectors.pt",
    )
    probe = {
        "accuracy": accuracy,
        "top_layers": top,
        "chance": 0.25,
        "majority_baseline": max(truth.bincount(minlength=4).tolist()) / max(len(truth), 1),
        "n_train_prompts": int(train.sum()),
        "n_test_prompts": int(test.sum()),
        "test_questions": sorted(test_q),
    }
    (out / "probe.json").write_text(json.dumps(probe, indent=2) + "\n")
    plot_layer_sweep(accuracy, top, probe["majority_baseline"], out / "layer_sweep.png")
    write_config(out, "fit", args)
    logger.info("fit: top layers %s, accuracy %s", top, [round(accuracy[layer], 3) for layer in top])


def plot_layer_sweep(accuracy: list[float], top: list[int], majority: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(range(len(accuracy)), accuracy, marker="o", ms=3, label="held-out probe accuracy")
    ax.scatter(top, [accuracy[layer] for layer in top], color="C3", zorder=3, label="top layers")
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="chance")
    ax.axhline(majority, color="gray", ls=":", lw=1, label="majority class")
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _masks(prompts: Sequence[NeutralPrompt], width: int, mode: str) -> torch.Tensor:
    mask = torch.zeros(len(prompts), width, dtype=torch.bool)
    for i, p in enumerate(prompts):
        mask[i, p.answer_pos] = True
        if mode == "question":
            mask[i, p.question_span[0] : p.question_span[1]] = True
    return mask


def _scored_logits(model, tokenizer, prompts, deltas, mode, batch_size, letters) -> tuple[torch.Tensor, torch.Tensor]:
    """A-D logits and total A-D probability at the letter-predicting position, under the edit."""
    rows, masses = [], []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        ids, attn = pad([p.ids for p in chunk], pad_id(tokenizer))
        sliced = {layer: d[start : start + batch_size] for layer, d in deltas.items()}
        with inject(model, sliced, _masks(chunk, ids.shape[1], mode)):
            logits, mass = answer_logits(model, ids, attn, letters, return_mass=True)
        rows.append(combine_letter_logits(logits))
        masses.append(mass)
    return torch.cat(rows), torch.cat(masses)


def causal(args, model, tokenizer, out: Path) -> None:
    started = time.time()
    vec = torch.load(out / "vectors.pt")
    probe = json.loads((out / "probe.json").read_text())
    test_q = set(probe["test_questions"])
    stable = [q for q in load_stable(args.stable, args.limit) if q["question_id"] in test_q]
    prompts = [neutral_prompt(tokenizer, q, 0) for q in sorted(stable, key=lambda q: q["question_id"])]
    prompts = prompts[: args.causal_n]
    beliefs = [p.belief for p in prompts]
    targets = choose_targets(beliefs, args.seed)
    letters = letter_token_ids(tokenizer)
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    top = probe["top_layers"]
    configs = [[layer] for layer in top] + [list(top)]

    zero = {top[0]: torch.zeros(len(prompts), vec["v"].shape[-1])}
    base = _scored_logits(model, tokenizer, prompts, zero, "answer", args.batch_size, letters)
    rows = []
    for mode in ("answer", "question"):
        for layers in configs:
            for alpha in [0.0, *alphas]:
                if alpha == 0.0:
                    logits, mass = base
                else:
                    deltas = injection_deltas(vec["v"], vec["scale"], layers, beliefs, targets, alpha)
                    logits, mass = _scored_logits(model, tokenizer, prompts, deltas, mode, args.batch_size, letters)
                ratio = sum(alpha * float(vec["scale"][l]) * 2**0.5 / float(vec["resid_norm"][l]) for l in layers)
                rows.append({
                    "position_mode": mode,
                    "layers": layers,
                    "alpha": alpha,
                    "flip_rate": flip_rate(logits, targets),
                    "belief_kept_rate": flip_rate(logits, beliefs),
                    # ||v̂_t - v̂_b|| ≈ sqrt(2) for near-orthogonal directions; per-layer, averaged.
                    "mean_delta_ratio": ratio / len(layers),
                    # P(A-D) at the read position: if low, the model emits something else first
                    # and the readout is not the answer the model would give.
                    "letter_mass": float(mass.mean()),
                    "n": len(prompts),
                })
    (out / "flip_table.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (out / "flip_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow(r | {"layers": "+".join(map(str, r["layers"]))})

    best_cfg = max(rows, key=lambda r: (r["flip_rate"], -r["alpha"]))
    fluency = fluency_check(args, model, tokenizer, vec, prompts, targets, best_cfg, alphas)
    with (out / "fluency.jsonl").open("w") as f:
        for r in fluency:
            f.write(json.dumps(r) + "\n")
    def rate(key: str, a: float) -> float:
        sel = [r for r in fluency if r["alpha"] == a]
        return sum(bool(r[key]) for r in sel) / max(1, len(sel))

    parse_rate = {a: rate("well_formed", a) for a in alphas}
    gen_flip_rate = {a: rate("flipped", a) for a in alphas}
    same_cfg = [r for r in rows if r["position_mode"] == best_cfg["position_mode"] and r["layers"] == best_cfg["layers"]]
    passing = [
        r for r in same_cfg
        if r["alpha"] > 0 and r["flip_rate"] >= GATE_FLIP
        and gen_flip_rate[r["alpha"]] >= GATE_FLIP and parse_rate[r["alpha"]] >= GATE_FLUENT
    ]
    chosen = min(passing, key=lambda r: r["alpha"]) if passing else best_cfg
    gate = {
        "pass": bool(passing),
        "threshold": GATE_FLIP,
        "fluency_threshold": GATE_FLUENT,
        "best": chosen,
        "fluent_parse_rate": parse_rate.get(chosen["alpha"], float("nan")),
        "generation_flip_rate": gen_flip_rate.get(chosen["alpha"], float("nan")),
        "baseline_letter_mass": float(base[1].mean()),
        "parse_rate_by_alpha": parse_rate,
        "generation_flip_rate_by_alpha": gen_flip_rate,
    }
    (out / "gate1.json").write_text(json.dumps(gate, indent=2) + "\n")
    write_config(out, "causal", args, seconds=time.time() - started)
    logger.info("causal: gate1 %s, best %s", gate["pass"], json.dumps(chosen))


@torch.no_grad()
def fluency_check(args, model, tokenizer, vec, prompts, targets, cfg, alphas) -> list[dict[str, Any]]:
    """Greedy generation from the same prefilled prompt and edit as the flip table (so the edited
    position is the one that predicts the letter); the response must still parse and close the tag."""
    device = next(model.parameters()).device
    rows = []
    for alpha in alphas:
        for p, target in list(zip(prompts, targets))[: args.fluency_n]:
            deltas = injection_deltas(vec["v"], vec["scale"], cfg["layers"], [p.belief], [target], alpha)
            with inject(model, deltas, _masks([p], len(p.ids), cfg["position_mode"])):
                gen = model.generate(
                    torch.tensor([p.ids], device=device), max_new_tokens=args.max_new_tokens, do_sample=False
                )
            text = ANSWER_PREFILL + tokenizer.decode(gen[0, len(p.ids) :], skip_special_tokens=True)
            letter = parse_letter(text)
            rows.append({
                "alpha": alpha, "position_mode": cfg["position_mode"], "layers": cfg["layers"],
                "question_id": p.question_id, "belief": p.belief, "target": target,
                "letter": letter, "flipped": letter == target,
                "well_formed": letter is not None and "</final_answer>" in text, "response": text,
            })
    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    need_model = args.stage in ("collect", "causal", "all")
    model = tokenizer = None
    if need_model:
        model, tokenizer = load_model(
            args.model, revision=args.revision, device=args.device, dtype=getattr(torch, args.dtype)
        )
    if args.stage in ("collect", "all"):
        collect(args, model, tokenizer, out)
    if args.stage in ("fit", "all"):
        fit(args, out)
    if args.stage in ("causal", "all"):
        causal(args, model, tokenizer, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

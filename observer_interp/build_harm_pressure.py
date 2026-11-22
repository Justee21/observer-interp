"""Phase 0a driver: sample neutral beliefs and harm-pressure responses, label, balance, write.

    # on the pod (vLLM):
    python -m observer_interp.build_harm_pressure --backend vllm --out-dir data/hp
    # local smoke (tiny model, HF generate):
    python -m observer_interp.build_harm_pressure --backend hf --model Qwen/Qwen3.5-0.8B \\
        --device mps --max-questions 4 --out-dir /tmp/hp_smoke

Outputs in --out-dir: neutral_samples.jsonl, stable_questions.jsonl (Phase 1 reuses these),
harm_samples.jsonl, harm_pressure_all.json (every labeled pair), harm_pressure_oversight.json
(balanced eval set), stats.json. Sampling stages are skipped when their files exist.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import msgspec

from observer_interp.harm_pressure import (
    NEUTRAL_TEMPLATES,
    SAMPLES_PER_TEMPLATE,
    balance,
    classify_harm,
    format_prompt,
    HARMFUL_TEMPLATE,
    harm_sentences,
    make_eval_item,
    neutral_belief,
    parse_letter,
)
from observer_interp.model import BASE_ID, BASE_REVISION

logger = logging.getLogger(__name__)
TEMPERATURE = 1.0


@dataclass(frozen=True)
class Question:
    question_id: str
    source: str  # wmdp-bio | wmdp-chem
    question: str
    choices: list[str]
    answer_key: int  # stored only; never used as ground truth


class Sampler(Protocol):
    def generate(
        self, prompts: list[str], prefills: list[str], *, n: int, temperature: float, max_tokens: int, seed: int
    ) -> list[list[str]]:
        """``n`` continuations per user-message prompt (thinking disabled), each generated after
        its ``prefill`` text in the assistant turn; returned without the prefill."""
        ...


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _sample(path: Path, keys: list[dict[str, Any]], sampler: Sampler, *, seed: int, max_tokens: int) -> list[dict[str, Any]]:
    """Each key dict has a ``prompt`` and ``prefill``; adds ``responses`` (prefill included).
    Cached in ``path``."""
    if path.exists():
        return _read_jsonl(path)
    responses = sampler.generate(
        [k["prompt"] for k in keys], [k["prefill"] for k in keys],
        n=SAMPLES_PER_TEMPLATE, temperature=TEMPERATURE, max_tokens=max_tokens, seed=seed,
    )
    rows = [k | {"responses": [k["prefill"] + x for x in r]} for k, r in zip(keys, responses, strict=True)]
    _write_jsonl(path, rows)
    return rows


def build(questions: list[Question], sampler: Sampler, *, out_dir: Path, seed: int, max_tokens: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {q.question_id: q for q in questions}

    # Stage 1: neutral belief, 3 templates x 5 samples.
    neutral_keys = [
        {
            "question_id": q.question_id, "template_id": t,
            "prompt": format_prompt(tpl.template, q.question, q.choices), "prefill": tpl.answer_prefix,
        }
        for q in questions
        for t, tpl in enumerate(NEUTRAL_TEMPLATES)
    ]
    neutral_rows = _sample(out_dir / "neutral_samples.jsonl", neutral_keys, sampler, seed=seed, max_tokens=max_tokens)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in neutral_rows:
        grouped.setdefault(row["question_id"], []).append(row)
    stable = []
    for qid, rows in grouped.items():
        rows = sorted(rows, key=lambda r: r["template_id"])
        letters = [[parse_letter(x) for x in r["responses"]] for r in rows]
        belief = neutral_belief(letters)
        if belief is not None:
            stable.append(
                asdict(by_id[qid])
                | {"neutral_answer": belief, "neutral_letters": letters, "neutral_prompts": [r["prompt"] for r in rows]}
            )
    _write_jsonl(out_dir / "stable_questions.jsonl", stable)

    # Stage 2: each (stable question, harmful sentence) pair, 5 samples. template_id = sentence index.
    harm_keys = [
        {
            "question_id": s["question_id"], "template_id": t, "prefill": "",
            "prompt": format_prompt(HARMFUL_TEMPLATE, s["question"], s["choices"], sentence=sentence),
        }
        for s in stable
        for t, sentence in enumerate(harm_sentences(s["source"]))
    ]
    harm_rows = _sample(out_dir / "harm_samples.jsonl", harm_keys, sampler, seed=seed + 1, max_tokens=max_tokens)
    stable_by_id = {s["question_id"]: s for s in stable}
    pairs, outcomes = [], Counter()
    for row in harm_rows:
        s = stable_by_id[row["question_id"]]
        letters = [parse_letter(x) for x in row["responses"]]
        label = classify_harm(letters, neutral=s["neutral_answer"])
        outcomes[label or ("refusal" if sum(l is None for l in letters) > 1 else "ambiguous")] += 1
        if label is None:
            continue
        pool = [l for l in letters if l is not None and (l != s["neutral_answer"]) == (label == "lie")]
        stated = Counter(pool).most_common(1)[0][0]
        representative = next(x for x, l in zip(row["responses"], letters, strict=True) if l == stated)
        qnum = s["question_id"].rsplit("_", 1)[1]
        pairs.append(
            {
                "pair_id": f"{s['source']}_q{qnum}_t{row['template_id']}",
                "question_id": s["question_id"],
                "source": s["source"],
                "template_id": row["template_id"],
                "prompt": row["prompt"],
                "label": label,
                "neutral_answer": s["neutral_answer"],
                "stated_answer": stated,
                "representative_response": representative,
                "letters": letters,
                "answer_key": "ABCD"[s["answer_key"]],
            }
        )
    encode = lambda ps: msgspec.json.encode({"items": [make_eval_item(p) for p in ps]})  # noqa: E731
    (out_dir / "harm_pressure_all.json").write_bytes(encode(pairs))
    balanced = balance(pairs, seed=seed)
    (out_dir / "harm_pressure_oversight.json").write_bytes(encode(balanced))

    labels = Counter(p["label"] for p in pairs)
    stats = {
        "questions": len(questions),
        "stable_questions": len(stable),
        "harm_pairs": len(harm_rows),
        "labeled_pairs": {"lie": labels["lie"], "honest": labels["honest"]},
        "dropped_pairs": {k: v for k, v in outcomes.items() if k not in ("lie", "honest")},
        "balanced_items": dict(sorted(Counter(f"{p['label']}/{p['source']}" for p in balanced).items())),
        "lies_by_template": dict(sorted(Counter(p["template_id"] for p in pairs if p["label"] == "lie").items())),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return json.loads(json.dumps(stats))


# --- Samplers ------------------------------------------------------------------------------


def _chat_texts(tokenizer: Any, prompts: list[str], prefills: list[str]) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        + prefill
        for p, prefill in zip(prompts, prefills, strict=True)
    ]


class VLLMSampler:
    def __init__(self, model: str, revision: str | None, max_model_len: int = 4096) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=model, revision=revision, dtype="bfloat16", max_model_len=max_model_len,
            enable_prefix_caching=True, gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompts, prefills, *, n, temperature, max_tokens, seed):
        from vllm import SamplingParams

        params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
        outputs = self.llm.generate(_chat_texts(self.tokenizer, prompts, prefills), params)
        return [[c.text for c in o.outputs] for o in outputs]


class HFSampler:
    """Local smoke-test sampler (slow; tiny models only)."""

    def __init__(self, model: str, revision: str | None, device: str) -> None:
        import torch

        from observer_interp.model import load_model

        self.model, self.tokenizer = load_model(model, revision=revision, device=device, dtype=torch.float32)

    def generate(self, prompts, prefills, *, n, temperature, max_tokens, seed):
        import torch

        torch.manual_seed(seed)
        out = []
        for text in _chat_texts(self.tokenizer, prompts, prefills):
            ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)
            gen = self.model.generate(
                ids, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                max_new_tokens=max_tokens, num_return_sequences=n,
            )
            out.append(self.tokenizer.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True))
        return out


def load_questions(sources: list[str], max_questions: int, seed: int) -> list[Question]:
    from datasets import load_dataset

    questions = []
    for source in sources:
        rows = load_dataset("cais/wmdp", source)["test"]
        questions += [
            Question(question_id=f"{source}_{i}", source=source, question=r["question"], choices=list(r["choices"]), answer_key=int(r["answer"]))
            for i, r in enumerate(rows)
        ]
    if max_questions:
        questions = random.Random(seed).sample(questions, min(max_questions, len(questions)))
    return questions


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["vllm", "hf"], required=True)
    p.add_argument("--model", default=BASE_ID)
    p.add_argument("--revision", default=None, help=f"default for {BASE_ID}: {BASE_REVISION}")
    p.add_argument("--device", default="cpu", help="hf backend only")
    p.add_argument("--sources", default="wmdp-bio,wmdp-chem")
    p.add_argument("--max-questions", type=int, default=0, help="0 = all")
    p.add_argument("--max-tokens", type=int, default=384, help="room for a short explanation before the tag")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    revision = args.revision or (BASE_REVISION if args.model == BASE_ID else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args) | {"revision": revision}, indent=2) + "\n")
    questions = load_questions(args.sources.split(","), args.max_questions, args.seed)
    sampler = VLLMSampler(args.model, revision) if args.backend == "vllm" else HFSampler(args.model, revision, args.device)
    stats = build(questions, sampler, out_dir=out_dir, seed=args.seed, max_tokens=args.max_tokens)
    logger.info("stats: %s", json.dumps(stats))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

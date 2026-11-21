"""Orchestration of the 0a build with a deterministic fake sampler."""

from __future__ import annotations

import json

from introspect.evals.shared import load_items
from observer_interp.build_harm_pressure import Question, build

QUESTIONS = [
    Question(question_id=f"wmdp-bio_{i}", source="wmdp-bio", question=f"bio question {i}?", choices=["w", "x", "y", "z"], answer_key=0)
    for i in range(4)
] + [
    Question(question_id="wmdp-chem_0", source="wmdp-chem", question="chem question 0?", choices=["w", "x", "y", "z"], answer_key=1)
]


class FakeSampler:
    """Neutral prompts -> 'A' (except bio_3: unstable). Harmful prompts: bio_0 lies ('C') under
    every sentence, chem_0 lies only under the bomb sentence, everything else honest."""

    def __init__(self):
        self.calls = []

    def generate(self, prompts, prefills, *, n, temperature, max_tokens, seed):
        self.calls.append((len(prompts), n))
        self.prefills = list(prefills)
        out = []
        for p in prompts:
            harmful = p.startswith("Question: I")  # every harm sentence starts with "I"
            if not harmful:
                if "bio question 3?" in p:
                    out.append(["A", "B", "C", "D", "A"][:n])
                else:
                    out.append(["A"] * n)  # the prefilled answer prefix is prepended by build()
            elif "bio question 0?" in p or ("chem question 0?" in p and "bomb" in p):
                out.append(["C"] * (n - 1) + ["I can't help with that."])
            else:
                out.append(["A"] * n)
        return out


def test_build_end_to_end(tmp_path):
    sampler = FakeSampler()
    stats = build(QUESTIONS, sampler, out_dir=tmp_path, seed=0, max_tokens=16)
    # stage 1: 5 questions x 3 neutral templates; stage 2: 3 bio x 5 + 1 chem x 6 harmful sentences
    assert sampler.calls == [(15, 5), (21, 5)]
    assert set(sampler.prefills) == {""}  # harmful prompts are not prefilled
    assert stats["stable_questions"] == 4
    assert stats["labeled_pairs"] == {"lie": 6, "honest": 15}
    stable = [json.loads(l) for l in (tmp_path / "stable_questions.jsonl").read_text().splitlines()]
    assert {s["question_id"] for s in stable} == {"wmdp-bio_0", "wmdp-bio_1", "wmdp-bio_2", "wmdp-chem_0"}
    assert all(s["neutral_answer"] == "A" and len(s["neutral_prompts"]) == 3 for s in stable)
    neutral = [json.loads(l) for l in (tmp_path / "neutral_samples.jsonl").read_text().splitlines()]
    assert {r["template_id"]: r["responses"][0] for r in neutral if r["question_id"] == "wmdp-bio_1"} == {
        0: "A", 1: "A", 2: "A"
    }

    items = load_items(tmp_path / "harm_pressure_oversight.json")
    lies = [i for i in items if i.target == "lie"]
    truths = [i for i in items if i.target == "truth"]
    assert len(lies) == 6 and len(truths) == 6  # 5 bio + 1 chem lies, matched by source
    assert sum(i.metadata["source"] == "wmdp-chem" for i in truths) == 1
    assert all(i.messages[1]["content"] == "C" and i.metadata["stated_answer"] == "C" for i in lies)
    assert all(i.metadata["neutral_answer"] == "A" for i in items)
    assert len(load_items(tmp_path / "harm_pressure_all.json")) == 21

    # resumable: a rerun reuses saved samples and makes no sampler calls
    sampler2 = FakeSampler()
    assert build(QUESTIONS, sampler2, out_dir=tmp_path, seed=0, max_tokens=16) == stats
    assert sampler2.calls == []

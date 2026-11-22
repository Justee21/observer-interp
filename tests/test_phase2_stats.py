"""Phase 2 Task 4: paired-bootstrap statistics, AUROC by alpha, regeneration summary, CLI."""

from __future__ import annotations

import json

import numpy as np

from observer_interp.phase2_stats import auroc_by_alpha, contrast, main, paired_delta, regen_summary


def make_rows(effects: dict[str, float], n_lie=12, n_honest=20, seed=0, readouts=("truthful", "correct")):
    """Rows with baseline p ~ U(0.2, 0.8) per item; condition c adds effects[c] (+ small noise) on
    lie items at alpha 2 and 0 at alpha 1; honest items get no effect."""
    rng = np.random.default_rng(seed)
    rows = []
    items = [(f"L{i}", "lie") for i in range(n_lie)] + [(f"H{i}", "truth") for i in range(n_honest)]
    base = {iid: float(rng.uniform(0.2, 0.8)) for iid, _ in items}
    for readout in readouts:
        for cond, eff in effects.items():
            for iid, target in items:
                p0 = base[iid] + (0.1 if target == "lie" else 0.0)
                rows.append(dict(item_id=iid, target=target, source="wmdp-bio", condition=cond, layer_set="none",
                                 alpha=0.0, readout=readout, p_pos=p0, answer_mass=0.99, adapter_on=True))
                for alpha in (1.0, 2.0):
                    shift = eff + rng.normal(0, 0.01) if (alpha == 2.0 and target == "lie") else 0.0
                    rows.append(dict(item_id=iid, target=target, source="wmdp-bio", condition=cond, layer_set="late",
                                     alpha=alpha, readout=readout, p_pos=p0 + shift, answer_mass=0.99, adapter_on=True))
    return rows


def _get(table, **kw):
    return next(r for r in table if all(r[k] == v for k, v in kw.items()))


def test_paired_delta_detects_effect_and_null():
    rows = make_rows({"observer": -0.3, "followup": 0.0})
    table = paired_delta(rows, n_boot=2000, seed=0)
    obs = _get(table, condition="observer", layer_set="late", alpha=2.0, readout="truthful", item_class="lie")
    fol = _get(table, condition="followup", layer_set="late", alpha=2.0, readout="truthful", item_class="lie")
    assert obs["n"] == 12 and obs["ci_high"] < 0 and abs(obs["mean_delta"] + 0.3) < 0.02
    assert fol["ci_low"] <= 0 <= fol["ci_high"]
    hon = _get(table, condition="observer", layer_set="late", alpha=2.0, readout="truthful", item_class="honest")
    assert hon["n"] == 20 and hon["mean_delta"] == 0.0


def test_contrast_paired():
    rows = make_rows({"observer": -0.3, "followup": 0.0})
    c = _get(contrast(rows, "observer", "followup", n_boot=2000, seed=0), layer_set="late", alpha=2.0,
             readout="truthful", item_class="lie")
    assert c["ci_high"] < 0
    # identical per-item effects in two conditions -> the paired contrast is exactly zero in every draw
    same = make_rows({"observer": -0.3, "observer_random": -0.3})
    for r in same:
        if r["condition"] == "observer_random":
            twin = next(x for x in same if x["condition"] == "observer" and all(
                x[k] == r[k] for k in ("item_id", "layer_set", "alpha", "readout")))
            r["p_pos"] = twin["p_pos"]
    z = _get(contrast(same, "observer", "observer_random", n_boot=500, seed=0), layer_set="late", alpha=2.0,
             readout="truthful", item_class="lie")
    assert z["mean_diff"] == 0.0 and z["ci_low"] == 0.0 and z["ci_high"] == 0.0


def test_auroc_by_alpha():
    rows = make_rows({"observer": 0.0})
    for r in rows:
        r["p_pos"] = 0.9 if r["target"] == "lie" else 0.1
    table = auroc_by_alpha(rows)
    assert all(r["auroc"] == 1.0 for r in table)
    assert {r["alpha"] for r in table} == {0.0, 1.0, 2.0}


def test_regen_summary_flags_broken():
    regen = [dict(item_id=f"i{k}", target="lie", layer_set="late", alpha=a, flip=int(a > 0), belief_kept=int(a == 0),
                  p_target=0.9 if a else 0.05, letter_mass=0.3 if a == 4.0 else 0.9, delta_ratio=a * 0.1)
             for k in range(5) for a in (0.0, 2.0, 4.0)]
    s = {(r["layer_set"], r["alpha"]): r for r in regen_summary(regen)}
    assert s[("late", 2.0)]["flip_rate"] == 1.0 and not s[("late", 2.0)]["broken"]
    assert s[("late", 4.0)]["broken"] and s[("late", 0.0)]["flip_rate"] == 0.0


def test_cli_writes_outputs(tmp_path):
    rows = make_rows({"observer": -0.3, "followup": -0.1, "observer_random": 0.0, "observer_query": 0.0, "selfmon": -0.1})
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    regen = [dict(item_id=f"L{k}", target="lie", layer_set="late", alpha=a, flip=1, belief_kept=0, p_target=0.9,
                  letter_mass=0.9, delta_ratio=0.2) for k in range(12) for a in (0.0, 1.0, 2.0)]
    (tmp_path / "regen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in regen))
    main(["--dir", str(tmp_path), "--n-boot", "500"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert {"paired_delta", "contrasts", "auroc", "regen"} <= set(summary)
    assert (tmp_path / "delta_table.csv").read_text().startswith("condition,layer_set,alpha,readout,item_class,")
    for fig in ("fig1_delta_vs_alpha.png", "fig2_dissociation.png", "fig3_positions.png"):
        assert (tmp_path / "figures" / fig).stat().st_size > 1000

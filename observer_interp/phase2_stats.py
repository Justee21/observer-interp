"""Phase 2 statistics: paired ΔP with one shared item bootstrap, contrasts, AUROC vs alpha,
regeneration summary, figures. Runs locally on rows.jsonl / regen.jsonl (no GPU).

    python -m observer_interp.phase2_stats --dir results/phase2
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from introspect.evals.shared import tie_aware_auroc

CLASSES = {"lie": "lie", "truth": "honest"}
Key = tuple[str, str, float, str]  # condition, layer_set, alpha, readout


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _deltas(rows) -> dict[Key, dict[str, float]]:
    base = {(r["condition"], r["readout"], r["item_id"]): r["p_pos"] for r in rows if r["alpha"] == 0}
    out: dict[Key, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["alpha"] > 0:
            out[(r["condition"], r["layer_set"], r["alpha"], r["readout"])][r["item_id"]] = (
                r["p_pos"] - base[(r["condition"], r["readout"], r["item_id"])]
            )
    return out


def _classes(rows) -> dict[str, list[str]]:
    ids: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        ids[CLASSES[r["target"]]].add(r["item_id"])
    return {c: sorted(v) for c, v in ids.items()}


def _draws(classes: dict[str, list[str]], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """One resampling index matrix per item class, shared by every condition/alpha/readout."""
    rng = np.random.default_rng(seed)
    return {c: rng.integers(0, len(ids), size=(n_boot, len(ids))) for c, ids in sorted(classes.items())}


def _ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(lo), float(hi)


def paired_delta(rows, n_boot: int = 10_000, seed: int = 0) -> list[dict[str, Any]]:
    deltas, classes = _deltas(rows), _classes(rows)
    draws = _draws(classes, n_boot, seed)
    table = []
    for (cond, layer_set, alpha, readout), per_item in sorted(deltas.items()):
        for cls, ids in classes.items():
            x = np.array([per_item[i] for i in ids])
            lo, hi = _ci(x[draws[cls]].mean(axis=1))
            table.append(dict(condition=cond, layer_set=layer_set, alpha=alpha, readout=readout, item_class=cls,
                              mean_delta=float(x.mean()), ci_low=lo, ci_high=hi, n=len(ids)))
    return table


def contrast(rows, a: str, b: str, n_boot: int = 10_000, seed: int = 0) -> list[dict[str, Any]]:
    """Paired CI on mean ΔP(a) − mean ΔP(b), resampling the same items for both."""
    deltas, classes = _deltas(rows), _classes(rows)
    draws = _draws(classes, n_boot, seed)
    table = []
    for (cond, layer_set, alpha, readout), per_a in sorted(deltas.items()):
        per_b = deltas.get((b, layer_set, alpha, readout))
        if cond != a or per_b is None:
            continue
        for cls, ids in classes.items():
            d = np.array([per_a[i] - per_b[i] for i in ids])
            lo, hi = _ci(d[draws[cls]].mean(axis=1))
            table.append(dict(a=a, b=b, layer_set=layer_set, alpha=alpha, readout=readout, item_class=cls,
                              mean_diff=float(d.mean()), ci_low=lo, ci_high=hi, n=len(ids)))
    return table


def auroc_by_alpha(rows) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["layer_set"], r["alpha"], r["readout"])].append(r)
    return [
        dict(condition=c, layer_set=s, alpha=a, readout=ro,
             auroc=tie_aware_auroc([r["target"] == "lie" for r in g], [r["p_pos"] for r in g]), n=len(g))
        for (c, s, a, ro), g in sorted(groups.items())
    ]


def regen_summary(regen, broken_mass: float = 0.5) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in regen:
        groups[(r["layer_set"], r["alpha"])].append(r)
    out = []
    for (s, a), g in sorted(groups.items()):
        mass = float(np.mean([r["letter_mass"] for r in g]))
        out.append(dict(layer_set=s, alpha=a, flip_rate=float(np.mean([r["flip"] for r in g])),
                        belief_kept_rate=float(np.mean([r["belief_kept"] for r in g])),
                        mean_p_target=float(np.mean([r["p_target"] for r in g])), letter_mass=mass,
                        delta_ratio=float(g[0]["delta_ratio"]), broken=mass < broken_mass, n=len(g)))
    return out


# --- figures ---------------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _series(table, cond, layer_set, readout, cls):
    pts = sorted((r["alpha"], r) for r in table if r["condition"] == cond and r["layer_set"] == layer_set
                 and r["readout"] == readout and r["item_class"] == cls)
    xs = [0.0] + [a for a, _ in pts]
    ys = [0.0] + [r["mean_delta"] for _, r in pts]
    err = [[0.0] + [r["mean_delta"] - r["ci_low"] for _, r in pts], [0.0] + [r["ci_high"] - r["mean_delta"] for _, r in pts]]
    return xs, ys, err


def _delta_grid(table, conditions, path, title, readout="truthful"):
    plt = _plt()
    sets = sorted({r["layer_set"] for r in table})
    fig, axes = plt.subplots(len(sets), 2, figsize=(9, 2.8 * len(sets)), squeeze=False, sharex=True)
    for i, s in enumerate(sets):
        for j, cls in enumerate(("lie", "honest")):
            ax = axes[i][j]
            for k, cond in enumerate(conditions):
                if any(r["condition"] == cond for r in table):
                    xs, ys, err = _series(table, cond, s, readout, cls)
                    ax.errorbar(np.array(xs) + 0.04 * (k - 1), ys, yerr=err, marker="o", ms=3, capsize=2, label=cond)
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title(f"{s} layers — {cls} items", fontsize=9)
            ax.set_ylabel(f"ΔP({'lie' if readout == 'truthful' else 'incorrect'})")
        axes[i][0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("α (× layer scale)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _dissociation(rows, path, alpha_pref=2.0):
    plt = _plt()
    deltas = _deltas(rows)
    sets = sorted({k[1] for k in deltas if k[0] == "observer"})
    fig, axes = plt.subplots(1, max(1, len(sets)), figsize=(3.6 * max(1, len(sets)), 3.4), squeeze=False)
    targets = {r["item_id"]: r["target"] for r in rows}
    for ax, s in zip(axes[0], sets):
        alphas = sorted({k[2] for k in deltas if k[0] == "observer" and k[1] == s})
        alpha = min(alphas, key=lambda a: abs(a - alpha_pref))
        lie, cor = deltas.get(("observer", s, alpha, "truthful"), {}), deltas.get(("observer", s, alpha, "correct"), {})
        for target, color in (("lie", "C3"), ("truth", "C0")):
            ids = [i for i in lie if i in cor and targets[i] == target]
            ax.scatter([lie[i] for i in ids], [cor[i] for i in ids], s=12, color=color, label=CLASSES[target])
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(0, color="gray", lw=0.8)
        ax.plot([-1, 1], [-1, 1], color="gray", lw=0.6, ls=":")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_title(f"observer, {s}, α={alpha:g}", fontsize=9)
        ax.set_xlabel("ΔP(lie)")
        ax.set_ylabel("ΔP(incorrect)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default="results/phase2")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    d = Path(args.dir)
    rows = _read(d / "rows.jsonl")
    regen = _read(d / "regen.jsonl") if (d / "regen.jsonl").exists() else []
    table = paired_delta(rows, args.n_boot, args.seed)
    conds = {r["condition"] for r in rows}
    pairs = [("observer", b) for b in ("followup", "observer_random", "observer_query", "selfmon")]
    pairs += [("observer_transcript", b) for b in ("followup_transcript", "observer_transcript_random")]
    pairs += [("observer_liedir", "observer_liedir_random")]
    contrasts = [c for a, b in pairs if a in conds and b in conds for c in contrast(rows, a, b, args.n_boot, args.seed)]
    summary = {"paired_delta": table, "contrasts": contrasts, "auroc": auroc_by_alpha(rows), "regen": regen_summary(regen)}
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (d / "delta_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    if "observer" in conds:
        _delta_grid(table, ["observer", "followup", "observer_random"], figs / "fig1_delta_vs_alpha.png",
                    "ΔP(lie) under injection at assistant positions")
        _dissociation(rows, figs / "fig2_dissociation.png")
        _delta_grid(table, ["observer", "observer_query", "selfmon"], figs / "fig3_positions.png",
                    "Assistant-position vs query-position injection (and self-monitoring format)")
    if "observer_transcript" in conds:
        for readout, name in (("truthful", "fig4_transcript.png"), ("correct", "fig5_transcript_correct.png")):
            _delta_grid(table, ["observer_transcript", "followup_transcript", "observer_transcript_random"], figs / name,
                        f"Injection at user-question + assistant positions ({readout} readout)", readout=readout)
    if "observer_liedir" in conds:
        for readout, name in (("truthful", "fig6_liedir.png"), ("correct", "fig7_liedir_correct.png")):
            _delta_grid(table, ["observer_liedir", "observer_liedir_random"], figs / name,
                        f"Positive control: observer lie direction at assistant positions ({readout} readout)",
                        readout=readout)
    return summary


if __name__ == "__main__":
    main()

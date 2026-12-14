"""Reproduce the paper's result tables from the prediction files in this repo.

Tables 2, 3 (CalSin-LLM vs. SyntMTE), Table 4 (2x2 ablation, MAE / R2 and
paired Wilcoxon contrasts) and Table 9 (2x2 ablation, acc@tau), plus the
SyntMTE / bare-adapter rows of Tables 1 and 5.

Replicates: "orig" + seeds 42, 1, 2 for CalSin-LLM; "synth_paper" + seeds
0, 1, 2 for SyntMTE.  Mean +- std uses ddof=1.

Usage:  python code/evaluate.py            (writes results/tables.md)
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evallib import TASKS, key_of, load_preds, gt_from, eval_model, paired_wilcoxon  # noqa: E402

SPLITS = {"kononova": "Kononova (918)", "icsd2025": "2025 ICSD (181)"}
RUNS = ["orig", "seed42", "seed1", "seed2"]
SYNT_RUNS = ["synth_paper", "synth_seed0", "synth_seed1", "synth_seed2"]
ABL = {"nomp_norag": "-MP, -RAG", "nomp_rag": "-MP, +RAG", "mp_norag": "+MP, -RAG", "mp_rag": "+MP, +RAG (full)"}
CONTRASTS = [("RAG alone", "nomp_rag", "nomp_norag"), ("MP alone", "mp_norag", "nomp_norag"),
             ("RAG given MP", "mp_rag", "mp_norag"), ("MP given RAG", "mp_rag", "nomp_rag"),
             ("full vs bare", "mp_rag", "nomp_norag")]


def ours(run, split, config):
    return load_preds(ROOT / f"predictions/calsin_llm/{run}/{split}/{config}.jsonl")


def syntmte(run, split):
    """SyntMTE CSV (degC) -> same structure as load_preds (K)."""
    df = pd.read_csv(ROOT / f"predictions/syntmte/{run}/{split}.csv")
    out = {}
    for _, r in df.iterrows():
        k = key_of(r["target_formula"], ast.literal_eval(r["precursor_formulas"]))
        c = lambda col: float(r[col]) + 273.15 if pd.notna(r[col]) else None
        out[k] = {"gt": {"calc": c("Calcination Temperature"), "sint": c("Sintering Temperature")},
                  "pred": {"calc": c("pred_calc_temp"), "sint": c("pred_sint_temp")}}
    return out


def pm(vals, r2=False):
    v = np.asarray(vals, float)
    return (f"{v.mean():.3f}" if r2 else f"{v.mean():.1f} ± {v.std(ddof=1):.1f}")


def metrics(G, X, task, snap=False):
    return eval_model(G, lambda k: X[k]["pred"][task], task, snap=snap)


def main():
    L = []
    for split, title in SPLITS.items():
        full = {r: ours(r, split, "mp_rag") for r in RUNS}
        magp = {r: ours(r, split, "mp_rag_magpie") for r in RUNS}
        synt = {r: syntmte(r, split) for r in SYNT_RUNS}
        G = gt_from(full["orig"])

        L += [f"\n# {title}\n", "## Table 2: MAE / RMSE / R2 (mean ± std over 4 runs)\n",
              "| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |", "|---|---|---|---|---|---|---|"]
        for name, reps in (("SyntMTE (w/ synth. data)", synt), ("CalSin-LLM (MPC)", full), ("CalSin-LLM (MAGPIE)", magp)):
            row = []
            for t in TASKS:
                per = [metrics(G, X, t) for X in reps.values()]
                row += [pm([p["MAE"] for p in per]), pm([p["RMSE"] for p in per]), pm([p["R2"] for p in per], r2=True)]
            L.append(f"| {name} | " + " | ".join(row) + " |")

        L += ["\n## Table 3: acc@tau [%]\n", "| Metric | Ours | SyntMTE (raw) | SyntMTE (snap) |", "|---|---|---|---|"]
        for t in TASKS:
            for a in ("acc50", "acc100"):
                L.append(f"| {t} @±{a[3:]} K | " + " | ".join([
                    pm([metrics(G, X, t)[a] for X in full.values()]),
                    pm([metrics(G, X, t)[a] for X in synt.values()]),
                    pm([metrics(G, X, t, snap=True)[a] for X in synt.values()])]) + " |")

        L += ["\n## Paired Wilcoxon vs. SyntMTE (orig vs. synth_paper; significant pairs over all 4x4 run pairs)\n",
              "| Model | task | p | sig pairs |", "|---|---|---|---|"]
        for name, reps in (("CalSin-LLM (MPC)", full), ("CalSin-LLM (MAGPIE)", magp)):
            for t in TASKS:
                f = lambda X: (lambda k: X[k]["pred"][t])
                p0 = paired_wilcoxon(G, f(reps["orig"]), f(synt["synth_paper"]), t)[0]
                ps = [paired_wilcoxon(G, f(X), f(Y), t)[0] for X in reps.values() for Y in synt.values()]
                L.append(f"| {name} | {t} | {p0:.3g} | {sum(p < 0.05 for p in ps)}/{len(ps)} |")

        abl = {c: {r: ours(r, split, c) for r in RUNS} for c in ABL}
        L += ["\n## Table 4: 2x2 ablation, MAE / R2\n", "| Config | calc MAE | calc R2 | sint MAE | sint R2 |", "|---|---|---|---|---|"]
        mean_mae = {}
        for c, lab in ABL.items():
            row = []
            for t in TASKS:
                per = [metrics(gt_from(X), X, t) for X in abl[c].values()]
                mean_mae[c, t] = np.mean([p["MAE"] for p in per])
                row += [pm([p["MAE"] for p in per]), pm([p["R2"] for p in per], r2=True)]
            L.append(f"| {lab} | " + " | ".join(row) + " |")

        L += ["\n## Table 4 contrasts (x vs. y; paired Wilcoxon over all 4x4 run pairs, p<0.05)\n",
              "| Contrast | task | mean ΔMAE [K] | sig pairs | orig-vs-orig p |", "|---|---|---|---|---|"]
        for name, x, y in CONTRASTS:
            for t in TASKS:
                ps = {}
                for rx, X in abl[x].items():
                    for ry, Y in abl[y].items():
                        ps[rx, ry] = paired_wilcoxon(gt_from(X), lambda k: X[k]["pred"][t], lambda k: Y[k]["pred"][t], t)[0]
                L.append(f"| {name} ({ABL[x]} vs. {ABL[y]}) | {t} | {mean_mae[x, t] - mean_mae[y, t]:+.1f} | "
                         f"{sum(p < 0.05 for p in ps.values())}/{len(ps)} | {ps['orig', 'orig']:.3g} |")

        L += ["\n## Table 9: 2x2 ablation, acc@tau [%]\n", "| Config | calc @±50 | calc @±100 | sint @±50 | sint @±100 |", "|---|---|---|---|---|"]
        for c, lab in ABL.items():
            L.append(f"| {lab} | " + " | ".join(
                pm([metrics(gt_from(X), X, t)[a] for X in abl[c].values()]) for t in TASKS for a in ("acc50", "acc100")) + " |")

        L += ["\n## Tables 1 / 5 (single run): augmentation-free rows\n",
              "| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |", "|---|---|---|---|---|---|---|"]
        bare = abl["nomp_norag"]["orig"]
        for name, X in (("SyntMTE (no synth. data)", syntmte("nosynth", split)), ("CalSin-LLM (bare)", bare)):
            GG = gt_from(X)
            row = [f"{metrics(GG, X, t)[m]:.3f}" if m == "R2" else f"{metrics(GG, X, t)[m]:.1f}" for t in TASKS for m in ("MAE", "RMSE", "R2")]
            L.append(f"| {name} | " + " | ".join(row) + " |")
        pvals = [paired_wilcoxon(gt_from(bare), lambda k: bare[k]["pred"][t], lambda k: syntmte("nosynth", split).get(k, {"pred": {t: None}})["pred"][t], t)[0] for t in TASKS]
        L.append(f"\nBare adapter vs. SyntMTE (no synth), paired Wilcoxon: calc p={pvals[0]:.3g}, sint p={pvals[1]:.3g}")

    md = "\n".join(L) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/tables.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

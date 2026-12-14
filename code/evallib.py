"""Shared evaluation for CalSin-LLM.

Metrics match the paper (Appendix B.2): per-task masking on available GT,
MAE / RMSE / R^2 and tolerance-banded accuracy acc@{50,100} K.
Paired Wilcoxon signed-rank on per-query absolute errors (B.3).
"""
import json
import math
import numpy as np
from scipy.stats import wilcoxon

TASKS = ("calc", "sint")
_GT_KEY = {"calc": "calcination", "sint": "sintering"}


def key_of(target, precursors):
    return (str(target), tuple(sorted(str(p) for p in precursors)))


def load_preds(path):
    """CalSin-LLM pred jsonl -> {key: {'gt': {...}, 'pred': {...}}}."""
    out = {}
    for ln in open(path):
        r = json.loads(ln)
        k = key_of(r["target"], r["precursors"])
        gt = r["ground_truth"]["temperatures_K"]
        p = r["predictions"][0].get("parsed") or {}
        pt = p.get("temperatures_K") or {}
        out[k] = {
            "gt": {t: _f(gt.get(_GT_KEY[t])) for t in TASKS},
            "pred": {t: _f(pt.get(_GT_KEY[t])) for t in TASKS},
        }
    return out


def _f(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def snap50(x, unit="C"):
    """Snap to the 50 degC label lattice (Table 3 protocol)."""
    if x is None:
        return None
    c = x - 273.15
    return round(c / 50.0) * 50.0 + 273.15


def score(pairs, snap=False):
    """pairs: list of (y_true, y_pred). y_pred None -> counted as a miss."""
    y = np.array([a for a, b in pairs], float)
    p = np.array([(snap50(b) if snap else b) if b is not None else np.nan
                  for a, b in pairs], float)
    ok = ~np.isnan(p)
    e = np.abs(p - y)
    n = len(y)
    return {
        "N": n,
        "cov": float(ok.mean()) if n else float("nan"),
        "MAE": float(np.nanmean(e)),
        "RMSE": float(np.sqrt(np.nanmean(e ** 2))),
        "R2": float(1 - np.nansum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)),
        "acc50": 100.0 * float(np.nansum(e <= 50) / n),
        "acc100": 100.0 * float(np.nansum(e <= 100) / n),
    }


def eval_model(gt_map, pred_fn, task, snap=False):
    """gt_map: {key: gt_dict}; pred_fn: key -> value or None."""
    pairs = [(g[task], pred_fn(k)) for k, g in gt_map.items() if g[task] is not None]
    return score(pairs, snap=snap)


def gt_from(preds):
    return {k: v["gt"] for k, v in preds.items()}


def paired_wilcoxon(gt_map, fn_a, fn_b, task):
    """Two-sided paired Wilcoxon on |err| differences; zero-exclusion (B.3)."""
    ea, eb = [], []
    for k, g in gt_map.items():
        if g[task] is None:
            continue
        a, b = fn_a(k), fn_b(k)
        if a is None or b is None:
            continue
        ea.append(abs(a - g[task]))
        eb.append(abs(b - g[task]))
    if len(ea) < 5:
        return float("nan"), len(ea)
    d = np.array(ea) - np.array(eb)
    if not np.any(d != 0):
        return 1.0, len(ea)
    return float(wilcoxon(ea, eb, zero_method="wilcox").pvalue), len(ea)


def fmt(tag, s):
    return (f"{tag:<34s} N={s['N']:<4d} MAE={s['MAE']:7.1f}  RMSE={s['RMSE']:7.1f}  "
            f"R2={s['R2']:+.3f}  acc@50={s['acc50']:5.1f}  acc@100={s['acc100']:5.1f}"
            + ("" if s["cov"] > 0.9999 else f"  cov={100*s['cov']:.1f}%"))

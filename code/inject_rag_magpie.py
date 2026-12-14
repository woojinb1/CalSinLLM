"""
MAGPIE RAG injection on the MERGED corpus (264-dim, corpus-standardized).
Mirrors inject_merged.py (MPC) but uses MAGPIE retriever, SAME original dedup
(regex target + raw-string precursors) for a fair MPC-vs-MAGPIE comparison.

Usage:
  python code/inject_rag_magpie.py --in <base> --out <out>
"""
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

IDX = Path(__file__).resolve().parents[1] / "data/corpus/magpie"
K_REFS = 3
TARGET_RE = re.compile(r"target product '([^']+)'")
PRECS_RE  = re.compile(r"precursors\s+(\[.*?\])")
FORMULA_TOK = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
_EP = ElementProperty.from_preset("magpie", impute_nan=True)


def norm_target(formula):
    out = {}
    for el, x in FORMULA_TOK.findall(formula or ""):
        if not el: continue
        out[el] = out.get(el, 0.0) + (float(x) if x else 1.0)
    s = sum(out.values()) or 1
    return tuple(sorted((el, round(v / s, 3)) for el, v in out.items()))


def recipe_key(t, precs):
    return (norm_target(t), tuple(sorted(precs)))


def parse_user(uc):
    mt = TARGET_RE.search(uc); mp = PRECS_RE.search(uc)
    return (mt.group(1) if mt else ""), (json.loads(mp.group(1).replace("'", '"')) if mp else [])


def _fmt_T(v):
    return f"{v:.0f} K" if isinstance(v, (int, float)) else "null"


def format_ref_block(refs):
    L = ["Reference reactions from chemically similar past syntheses:"]
    for i, r in enumerate(refs, 1):
        L.append(f"  {i}. Precursors {r['precursors']} -> product '{r['target']}'  "
                 f"(group: {r.get('group','other')}, calcination: {_fmt_T(r.get('calc_K'))}, "
                 f"sintering: {_fmt_T(r.get('sint_K'))})")
    L.append("(These references illustrate temperature ranges typical for similar "
             "chemistry. Use them as context but apply your own reasoning; do not "
             "simply copy the values.)")
    return "\n".join(L) + "\n\n"


def inject_block(uc, rb):
    if "Reason step-by-step:" in uc:
        h, t = uc.split("Reason step-by-step:", 1)
        return f"{h.rstrip()}\n\n{rb}Reason step-by-step:{t}"
    return rb + uc


def magpie(f):
    try:
        v = np.array(_EP.featurize(Composition(f)), dtype=np.float32)
        return v if len(v) == 132 and np.all(np.isfinite(v)) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    args = ap.parse_args()

    corp = np.load(IDX / "train_features.npy")[:, :264].astype(np.float32)
    meta = [json.loads(l) for l in (IDX / "train_meta.jsonl").open()]
    st = np.load(IDX / "standardization_stats.npz")
    tm, ts, pm, ps = st["tgt_mean"], st["tgt_std"], st["prc_mean"], st["prc_std"]
    print(f"[INFO] merged MAGPIE corpus {len(meta)}  emb {corp.shape}", flush=True)

    rows = []
    for ln in Path(args.inp).open():
        e = json.loads(ln); t, precs = parse_user(e["messages"][1]["content"])
        rows.append({"target": t, "precursors": precs, "ex": e})

    uniq = set()
    for r in rows:
        uniq.add(r["target"]); uniq.update(r["precursors"])
    cache = {f: magpie(f) for f in sorted(uniq)}

    test = np.full((len(rows), 264), np.nan, np.float32)
    for i, r in enumerate(rows):
        t = cache.get(r["target"])
        tv = (t - tm) / np.where(ts == 0, 1, ts) if t is not None else np.zeros(132, np.float32)
        prs = [cache[p] for p in r["precursors"] if cache.get(p) is not None]
        pv = (np.mean(np.stack(prs), 0) - pm) / np.where(ps == 0, 1, ps) if prs else np.zeros(132, np.float32)
        test[i] = np.concatenate([tv, pv])

    def l2(a):
        a = np.nan_to_num(a, nan=0.0)
        n = np.linalg.norm(a, axis=1, keepdims=True)
        return a / np.where(n == 0, 1, n)
    sims = l2(test) @ l2(corp).T

    ck = {}
    for i, m in enumerate(meta):
        ck.setdefault(recipe_key(m["target"], m["precursors"]), []).append(i)
    nm = 0
    for i, r in enumerate(rows):
        bad = ck.get(recipe_key(r["target"], r["precursors"]), [])
        if bad: sims[i, bad] = -np.inf; nm += len(bad)
    print(f"[INFO] dedup masked {nm}", flush=True)

    with Path(args.out).open("w") as fo:
        for i, r in enumerate(rows):
            idx = np.argpartition(-sims[i], K_REFS)[:K_REFS]
            idx = idx[np.argsort(-sims[i, idx])]
            refs = [meta[j] for j in idx]
            ex = r["ex"]
            ex["messages"][1]["content"] = inject_block(ex["messages"][1]["content"], format_ref_block(refs))
            ex["retrieved_refs"] = [
                {"target": refs[k]["target"], "precursors": refs[k]["precursors"],
                 "group": refs[k].get("group"), "calc_K": refs[k].get("calc_K"),
                 "sint_K": refs[k].get("sint_K"), "sim": float(sims[i, idx[k]])} for k in range(len(idx))]
            fo.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()

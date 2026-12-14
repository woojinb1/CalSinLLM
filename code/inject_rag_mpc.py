"""
Inject MPC RAG (top-3) into a no-RAG prompt JSONL, using the 33,371-recipe
corpus index in data/corpus/mpc.

  MPC embed test -> split-normalize -> cosine vs corpus -> dedup exact recipe
  -> top-3 -> inject "Reference reactions ..." block before "Reason step-by-step:".

Usage:
  RETRIEVAL_RETRO_DIR=<clone of Retrieval-Retro> \
  python code/inject_rag_mpc.py --in <base.jsonl> --out <out_rag.jsonl>

RETRIEVAL_RETRO_DIR must contain featurize.py, models/ and
dataset/year/year_train_mpc.pt from the Retrieval-Retro repository.
"""
import argparse, json, os, re, sys, warnings
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RR_REPO = Path(os.environ.get("RETRIEVAL_RETRO_DIR", "Retrieval-Retro"))
sys.path.insert(0, str(RR_REPO))
from featurize import composition_to_graph
from models import MPC
from pymatgen.core import Composition

CORPUS_DIR = ROOT / "data/corpus/mpc"
CORPUS_FEAT = CORPUS_DIR / "train_features.npy"
CORPUS_META = CORPUS_DIR / "train_meta.jsonl"
MPC_CKPT = ROOT / "checkpoints/mpc_encoder/best_mpc.pt"
SAMPLE_DS = RR_REPO / "dataset/year/year_train_mpc.pt"
K_REFS = 3

TARGET_RE = re.compile(r"target product '([^']+)'")
PRECS_RE  = re.compile(r"precursors\s+(\[.*?\])")


FORMULA_TOK = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")

def norm_target(formula):
    """ORIGINAL build_mpc_retrieval.py norm_target: regex tokenizer, fractional."""
    out = {}
    for el, x in FORMULA_TOK.findall(formula or ""):
        if not el: continue
        out[el] = out.get(el, 0.0) + (float(x) if x else 1.0)
    s = sum(out.values()) or 1
    return tuple(sorted((el, round(v / s, 3)) for el, v in out.items()))


def recipe_key(t, precs):
    # ORIGINAL dedup key: (regex-norm target, sorted RAW precursor strings)
    return (norm_target(t), tuple(sorted(precs)))


def parse_user(uc):
    mt = TARGET_RE.search(uc); mp = PRECS_RE.search(uc)
    t = mt.group(1) if mt else ""
    precs = json.loads(mp.group(1).replace("'", '"')) if mp else []
    return t, precs


def _fmt_T(v):
    return f"{v:.0f} K" if isinstance(v, (int, float)) else "null"


def format_ref_block(refs):
    L = ["Reference reactions from chemically similar past syntheses:"]
    for i, r in enumerate(refs, 1):
        L.append(f"  {i}. Precursors {r['precursors']} -> product '{r['target']}'  "
                 f"(group: {r.get('group','other')}, "
                 f"calcination: {_fmt_T(r.get('calc_K'))}, "
                 f"sintering: {_fmt_T(r.get('sint_K'))})")
    L.append("(These references illustrate temperature ranges typical for similar "
             "chemistry. Use them as context but apply your own reasoning; do not "
             "simply copy the values.)")
    return "\n".join(L) + "\n\n"


def inject_block(uc, ref_block):
    for marker in ["Reason step-by-step:"]:
        if marker in uc:
            head, tail = uc.split(marker, 1)
            return f"{head.rstrip()}\n\n{ref_block}{marker}{tail}"
    return ref_block + uc


def load_mpc(device):
    ckpt = torch.load(MPC_CKPT, map_location=device, weights_only=False)
    sa = ckpt["args"]
    sample = torch.load(SAMPLE_DS, map_location=device, weights_only=False)[0]
    model = MPC(sa["input_dim"], sa["hidden_dim"], sample.y_lb_one.shape[0], device).to(device)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    return model


def embed_unique(model, formulas, device, bs=128):
    cache = {}; graphs, fs = [], []
    for f in formulas:
        try: graphs.append(composition_to_graph(f)); fs.append(f)
        except Exception: cache[f] = None
    with torch.no_grad():
        for s in range(0, len(graphs), bs):
            chunk = graphs[s:s+bs]; cfs = fs[s:s+bs]
            try:
                b = Batch.from_data_list(chunk).to(device)
                _, emb, _ = model(b, None); emb = emb.detach().cpu().numpy()
                for j, f in enumerate(cfs): cache[f] = emb[j]
            except Exception:
                for j, g in enumerate(chunk):
                    try:
                        bb = Batch.from_data_list([g]).to(device)
                        _, emb, _ = model(bb, None)
                        cache[cfs[j]] = emb.detach().cpu().numpy().squeeze(0)
                    except Exception:
                        cache[cfs[j]] = None
    return cache


W = 0.65  # target-half weight (set by --w); 0.5 == original equal weight

def split_norm(a, eps=1e-9):
    """Weighted: dot(sn(q),sn(c)) = W*target_cos + (1-W)*precursor_cos."""
    a = np.nan_to_num(a, nan=0.0)
    h1 = a[:, :32] / (np.linalg.norm(a[:, :32], axis=1, keepdims=True) + eps)  # target (unit)
    h2 = a[:, 32:] / (np.linalg.norm(a[:, 32:], axis=1, keepdims=True) + eps)  # precursor (unit)
    return np.concatenate([np.sqrt(W) * h1, np.sqrt(1.0 - W) * h2], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--w", type=float, default=0.65, help="target-half weight (0.5=equal)")
    args = ap.parse_args()
    global W
    W = args.w
    print(f"[INFO] target-half weight W={W}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus_emb = np.load(CORPUS_FEAT)
    corpus_meta = [json.loads(l) for l in CORPUS_META.open()]
    print(f"[INFO] corpus {len(corpus_meta)}  emb {corpus_emb.shape}  device {device}", flush=True)

    rows = []
    for ln in Path(args.inp).open():
        e = json.loads(ln)
        t, precs = parse_user(e["messages"][1]["content"])
        rows.append({"target": t, "precursors": precs, "ex": e})
    print(f"[INFO] test {len(rows)} rows", flush=True)

    model = load_mpc(device)
    uniq = set()
    for r in rows:
        if r["target"]: uniq.add(r["target"])
        uniq.update(r["precursors"])
    cache = embed_unique(model, sorted(uniq), device)

    test_emb = np.full((len(rows), 64), np.nan, np.float32)
    for i, r in enumerate(rows):
        t = cache.get(r["target"]); t = np.zeros(32) if t is None else t
        ps = [cache[p] for p in r["precursors"] if cache.get(p) is not None]
        pm = np.mean(np.stack(ps), 0).astype(np.float32) if ps else np.zeros(32, np.float32)
        test_emb[i] = np.concatenate([t, pm])

    sims = split_norm(test_emb) @ split_norm(corpus_emb).T
    # dedup exact recipe
    ck = {}
    for i, m in enumerate(corpus_meta):
        ck.setdefault(recipe_key(m["target"], m["precursors"]), []).append(i)
    n_mask = 0
    for i, r in enumerate(rows):
        bad = ck.get(recipe_key(r["target"], r["precursors"]), [])
        if bad: sims[i, bad] = -np.inf; n_mask += len(bad)
    print(f"[INFO] dedup masked {n_mask} exact-recipe matches", flush=True)

    n = 0
    with Path(args.out).open("w") as fo:
        for i, r in enumerate(rows):
            idx = np.argpartition(-sims[i], K_REFS)[:K_REFS]
            idx = idx[np.argsort(-sims[i, idx])]
            refs = [corpus_meta[j] for j in idx]
            ex = r["ex"]
            ex["messages"][1]["content"] = inject_block(ex["messages"][1]["content"], format_ref_block(refs))
            ex["retrieved_refs"] = [
                {"target": refs[k]["target"], "precursors": refs[k]["precursors"],
                 "group": refs[k].get("group"), "calc_K": refs[k].get("calc_K"),
                 "sint_K": refs[k].get("sint_K"), "sim": float(sims[i, idx[k]])}
                for k in range(len(idx))]
            fo.write(json.dumps(ex, ensure_ascii=False) + "\n"); n += 1
    print(f"[saved] {args.out}  ({n} rows)", flush=True)
    s1 = np.array([max(sims[i]) for i in range(len(rows))])
    print(f"[INFO] top-1 sim median={np.median(s1):.3f}  <0.85: {(s1<0.85).sum()}", flush=True)


if __name__ == "__main__":
    main()

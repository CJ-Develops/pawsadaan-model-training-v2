"""Which levers raise accuracy most? VALIDATION ONLY (test split is used up).

Compares, per model variant, the app-style score: each query photo vs each cat, where a cat is
represented by its first k gallery photos (k = 1 like today's single CatProfile photo, 3, 5, all)
and the cat score is the best of those photos. Metrics: top-1 over cats, and recall at a cat-level
false-match rate <= 1% (threshold re-set per variant on these same pairs, as calibration does).
Variants: v1, seed 1, seed 42, ensemble (seed 1 + seed 42 averaged), and each with horizontal-flip
test-time augmentation. Note seed 1/42 picked their epoch on validation (slightly optimistic);
differences between k values within one model are fair.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import Evaluator, embed, load_model  # noqa: E402

CKPT = {"v1": "runs/data2_v1_reference/best.pt",
        "seed1": "runs/data2_dinov2_lr3e-05_seed1/best.pt",
        "seed42": "runs/data2_dinov2_lr3e-05_seed42/best.pt"}
ev = Evaluator("pawsadaan", "validation")
q = np.array([r["identity"] for r in ev.queries]); g = np.array([r["identity"] for r in ev.gallery])

emb = {}
for name, path in CKPT.items():
    model = load_model(str(ROOT / path)).to("cuda")
    for flip in (False, True):
        qi = ev.query_images.flip(-1) if flip else ev.query_images
        gi = ev.gallery_images.flip(-1) if flip else ev.gallery_images
        emb[(name, flip)] = (torch.from_numpy(embed(model, qi, "cuda")), torch.from_numpy(embed(model, gi, "cuda")))
    del model; torch.cuda.empty_cache()

def combine(parts):
    qe = F.normalize(sum(emb[p][0] for p in parts), dim=1)
    ge = F.normalize(sum(emb[p][1] for p in parts), dim=1)
    return (qe @ ge.T).numpy()

variants = {
    "v1": [("v1", False)], "v1 + flip": [("v1", False), ("v1", True)],
    "seed42": [("seed42", False)], "seed42 + flip": [("seed42", False), ("seed42", True)],
    "seed1": [("seed1", False)],
    "ensemble s1+s42": [("seed1", False), ("seed42", False)],
    "ensemble s1+s42 + flip": [("seed1", False), ("seed42", False), ("seed1", True), ("seed42", True)],
}
cols_of = defaultdict(list)
for i, c in enumerate(g):
    cols_of[c].append(i)  # gallery order is the hash-stable order used by evaluate.py
cats = np.array(sorted(cols_of))
own = np.searchsorted(cats, q)

print(f"validation: {len(q)} query photos, {len(set(q))} cats, {len(cats)} gallery cats (incl. decoys)")
print(f"{'variant':26s}" + "".join(f"{'k='+str(k):>16}" for k in (1, 3, 5, "all")))
print(f"{'':26s}" + "      top1 recall@1%" * 4)
for vname, parts in variants.items():
    sim = combine(parts)
    cells = []
    for k in (1, 3, 5, None):
        cat_sim = np.stack([sim[:, cols_of[c][:k]].max(axis=1) for c in cats], axis=1)
        top1 = (cat_sim.argmax(axis=1) == own).mean()
        same = np.zeros_like(cat_sim, bool); same[np.arange(len(q)), own] = True
        fpr, tpr, _ = roc_curve(same.ravel(), cat_sim.ravel())
        cells.append(f"{top1:>10.3f}{tpr[fpr <= 0.01].max():>6.3f}")
    print(f"{vname:26s}" + "".join(cells))

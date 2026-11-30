"""Diagnostic only (nothing is selected or tuned from this): v1 vs v2 on the test split,
split into the 12 original test cats and the 8 November test cats. Uses evaluate.per_query."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import Evaluator, load_model, per_query, single_reference_columns  # noqa: E402

SPLITS = Path(r"C:\Users\John Arcilla\Documents\PawSaDaan Source Folder\PawSaDaan AI Training Collated v2"
              r"\03_TRAINING_PREPARATION\identity_splits.csv")
new_cats = {"psd_" + r["identity"] for r in csv.DictReader(SPLITS.open(encoding="utf-8"))
            if r["assigned_in"] == "2026-11-11"}
models = {"v1": "runs/data2_v1_reference/best.pt", "v2": "runs/data2_dinov2_lr3e-05_seed1/best.pt"}
device = "cuda"
ev = Evaluator("pawsadaan", "test")
q = np.array([r["identity"] for r in ev.queries]); g = np.array([r["identity"] for r in ev.gallery])
single = single_reference_columns(g)
res = {}
for name, path in models.items():
    sim = ev.similarities(load_model(str(ROOT / path)).to(device), device)
    full = per_query(sim, q, g)
    one = per_query(sim[:, single], q, g[single])
    res[name] = dict(mAP=full["mAP"], top1=full["top1"], one_top1=one["top1"])
for label, mask in [("original 12 test cats", ~np.isin(q, list(new_cats))),
                    ("November 8 test cats", np.isin(q, list(new_cats)))]:
    print(f"{label}: {mask.sum()} query photos")
    for name in models:
        r = res[name]
        print(f"  {name}: mAP {r['mAP'][mask].mean():.3f}  top1 {r['top1'][mask].mean():.3f}  "
              f"1-ref top1 {r['one_top1'][mask].mean():.3f}")
print("per cat (mAP v1 -> v2):")
for cat in sorted(set(q), key=str.lower):
    m = q == cat
    tag = "NEW" if cat in new_cats else "old"
    print(f"  {tag} {cat.removeprefix('psd_'):24s} n={m.sum():3d}  {res['v1']['mAP'][m].mean():.3f} -> "
          f"{res['v2']['mAP'][m].mean():.3f}")

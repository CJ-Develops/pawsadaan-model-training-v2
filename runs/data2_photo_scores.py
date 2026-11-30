"""Per-photo / per-cat validation scores for v1 vs the two data2 seeds (one reference photo per cat).

App-like setup: every query photo is compared with ONE reference photo per cat (19 validation
cats + 49 decoys). For each model the threshold is the one that keeps pairwise FPR <= 1% on these
pairs (the calibrate_and_export rule). Writes runs/data2_photo_scores.csv and prints a per-cat table.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import Evaluator, load_model, single_reference_columns, verification  # noqa: E402

MODELS = {"v1": "runs/data2_v1_reference/best.pt",
          "seed1": "runs/data2_dinov2_lr3e-05_seed1/best.pt",
          "seed42": "runs/data2_dinov2_lr3e-05_seed42/best.pt"}
device = "cuda" if torch.cuda.is_available() else "cpu"
ev = Evaluator("pawsadaan", "validation")
q_ids = np.array([r["identity"] for r in ev.queries])
g_ids = np.array([r["identity"] for r in ev.gallery])
cols = single_reference_columns(g_ids)
ref_ids = g_ids[cols]
own_col = np.searchsorted(ref_ids, q_ids)  # ref_ids is sorted (gallery built in identity order)
assert (ref_ids[own_col] == q_ids).all()

out = {}
for name, path in MODELS.items():
    sim = ev.similarities(load_model(path).to(device), device)[:, cols]
    thr = verification((q_ids[:, None] == ref_ids[None, :]).ravel(), sim.ravel())["threshold_at_fpr_0.01"]
    same = sim[np.arange(len(q_ids)), own_col]
    other = sim.copy(); other[np.arange(len(q_ids)), own_col] = -1
    best_other = other.max(axis=1)
    out[name] = dict(thr=thr, same=same, best_other=best_other,
                     wrong_cat=ref_ids[other.argmax(axis=1)],
                     top1=same > best_other, found=same >= thr, false_flag=best_other >= thr)

with open("runs/data2_photo_scores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["cat", "group", "photo"] + [f"{m}_{k}" for m in MODELS
                                            for k in ("same_cat_score", "best_other_score", "best_other_cat", "found", "top1")])
    for i, r in enumerate(ev.queries):
        w.writerow([r["identity"].removeprefix("psd_"), r["group"], r["image_path"]] +
                   [x for m in MODELS for x in (round(float(out[m]["same"][i]), 3),
                    round(float(out[m]["best_other"][i]), 3), out[m]["wrong_cat"][i].removeprefix("psd_"),
                    int(out[m]["found"][i]), int(out[m]["top1"][i]))])

print("thresholds (pairwise FPR<=1%, 1 ref/cat):", {m: round(out[m]["thr"], 3) for m in MODELS})
print(f"{'cat':22s}{'n':>4}  " + "  ".join(f"{m+' found':>12}{m+' avg':>10}" for m in MODELS))
for cat in sorted(set(q_ids), key=lambda c: c.lower()):
    k = q_ids == cat
    print(f"{cat.removeprefix('psd_'):22s}{k.sum():>4}  " + "  ".join(
        f"{int(out[m]['found'][k].sum()):>8}/{k.sum():<3}{out[m]['same'][k].mean():>10.3f}" for m in MODELS))
n = len(q_ids)
print(f"{'TOTAL':22s}{n:>4}  " + "  ".join(
    f"{int(out[m]['found'].sum()):>8}/{n:<3}{out[m]['same'].mean():>10.3f}" for m in MODELS))
for m in MODELS:
    print(f"{m}: photos found {out[m]['found'].mean():.1%}, right cat ranked first {out[m]['top1'].mean():.1%}, "
          f"photos whose best wrong cat also passes the threshold {out[m]['false_flag'].mean():.1%}")

"""Option 1 (2026-11-11): weight of evidence for seed 42 vs v1, pooling validation + test cats.

Both splits are already used (validation picked seed 42's epoch; test was seen before seed 42 was
scored), so this is supporting evidence, not a clean final score. Nothing is selected from it.

Paired cat bootstrap (1000 resamples of cats, same resample for both models) of seed42 - v1:
  * pooled over all 39 cats, and per split;
  * subgroups: November-batch cats, original cats (same-day split), different-day (cross_session).
Metrics per query photo: mAP, top-1 (all gallery photos), top-1 with one reference photo per cat,
"found" = own cat's single reference >= the model's own threshold (v1 0.5165 deployed, seed 42
0.4700 from validation); per pair: pairwise FPR at that threshold, TPR at pairwise FPR 1%.
Writes results/pooled_val_test_v1_vs_seed42.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RESULTS_DIR, SEED  # noqa: E402
from evaluate import Evaluator, load_model, per_query, single_reference_columns  # noqa: E402

MODELS = {"v1": ("runs/data2_v1_reference/best.pt", 0.5165491104125977),
          "seed42": ("runs/data2_dinov2_lr3e-05_seed42/best.pt", 0.4699667692184448)}
SPLITS_CSV = Path(r"C:\Users\John Arcilla\Documents\PawSaDaan Source Folder\PawSaDaan AI Training "
                  r"Collated v2\03_TRAINING_PREPARATION\identity_splits.csv")
NEW = {"psd_" + r["identity"] for r in csv.DictReader(SPLITS_CSV.open(encoding="utf-8"))
       if r["assigned_in"] == "2026-11-11"}
ROUNDS = 1000

# Per split: per-query arrays and per-query single-reference rows (for pair metrics).
data = []  # one dict per split
for split in ("validation", "test"):
    ev = Evaluator("pawsadaan", split)
    q = np.array([r["identity"] for r in ev.queries]); g = np.array([r["identity"] for r in ev.gallery])
    groups = np.array([r["group"] for r in ev.queries])
    cols = single_reference_columns(g); ref = g[cols]
    same1 = q[:, None] == ref[None, :]
    entry = dict(split=split, q=q, groups=groups, same1=same1, m={})
    for name, (path, thr) in MODELS.items():
        sim = ev.similarities(load_model(str(ROOT / path)).to("cuda"), "cuda")
        full, one = per_query(sim, q, g), per_query(sim[:, cols], q, ref)
        s1 = sim[:, cols]
        entry["m"][name] = dict(mAP=full["mAP"], top1=full["top1"], one_top1=one["top1"],
                                found=(s1[same1] >= thr).astype(float),  # one own ref per query
                                s1=s1, thr=thr)
        torch.cuda.empty_cache()
    data.append(entry)

def metrics(rows_by_split):
    """rows_by_split: list (per split) of query index arrays (may repeat). Returns per-model dict."""
    out = {}
    for name in MODELS:
        vals = {k: [] for k in ("mAP", "top1", "one_top1", "found")}
        pos, neg, fp = [], [], 0; n_neg = 0
        for d, rows in zip(data, rows_by_split):
            if len(rows) == 0:
                continue
            m = d["m"][name]
            for k in vals:
                vals[k].append(m[k][rows])
            s, same = m["s1"][rows], d["same1"][rows]
            pos.append(s[same]); neg.append(s[~same])
            fp += int((s[~same] >= m["thr"]).sum()); n_neg += int((~same).sum())
        r = {k: float(np.concatenate(v).mean()) for k, v in vals.items()}
        labels = np.concatenate([np.ones(sum(map(len, pos))), np.zeros(sum(map(len, neg)))])
        scores = np.concatenate(pos + neg)
        fpr, tpr, _ = roc_curve(labels, scores)
        r["one_ref_tpr_at_fpr_1pct"] = float(tpr[fpr <= 0.01].max())
        r["pairwise_fpr_at_threshold"] = fp / n_neg
        out[name] = r
    return out

def analyse(select):
    """select(d) -> boolean mask over that split's queries. Paired cat bootstrap of seed42 - v1."""
    masks = [select(d) for d in data]
    cats = [(i, c) for i, (d, mk) in enumerate(zip(data, masks)) for c in np.unique(d["q"][mk])]
    rows_of = {(i, c): np.flatnonzero(masks[i] & (data[i]["q"] == c)) for i, c in cats}
    point = metrics([np.flatnonzero(mk) for mk in masks])
    rng = np.random.default_rng(SEED)
    gaps = {k: [] for k in point["v1"]}
    for _ in range(ROUNDS):
        pick = [cats[j] for j in rng.integers(0, len(cats), len(cats))]
        rows = [np.concatenate([rows_of[p] for p in pick if p[0] == i] or [np.array([], int)])
                for i in range(len(data))]
        m = metrics(rows)
        for k in gaps:
            gaps[k].append(m["seed42"][k] - m["v1"][k])
    res = dict(cats=len(cats), queries=int(sum(mk.sum() for mk in masks)), metrics={})
    for k, v in gaps.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        res["metrics"][k] = dict(v1=round(point["v1"][k], 4), seed42=round(point["seed42"][k], 4),
                                 gap=round(point["seed42"][k] - point["v1"][k], 4),
                                 ci95=[round(float(lo), 4), round(float(hi), 4)],
                                 seed42_ahead=round(float(np.mean(np.array(v) > 0)), 3))
    return res

ANALYSES = {
    "pooled (validation + test)": lambda d: np.ones(len(d["q"]), bool),
    "validation only": lambda d: np.full(len(d["q"]), d["split"] == "validation"),
    "test only": lambda d: np.full(len(d["q"]), d["split"] == "test"),
    "November-batch cats": lambda d: np.isin(d["q"], list(NEW)),
    "original cats, same-day split": lambda d: ~np.isin(d["q"], list(NEW)) & (d["groups"] == "session_unknown"),
    "different-day (cross_session)": lambda d: d["groups"] == "cross_session",
}
report = {}
for title, fn in ANALYSES.items():
    r = report[title] = analyse(fn)
    print(f"\n{title}: {r['cats']} cats, {r['queries']} query photos  (seed42 - v1, 95% CI, P(seed42 ahead))")
    for k, m in r["metrics"].items():
        print(f"  {k:28s} v1 {m['v1']:.3f}  seed42 {m['seed42']:.3f}  {m['gap']:+.3f}  "
              f"[{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]  {m['seed42_ahead']:.2f}")
(RESULTS_DIR / "pooled_val_test_v1_vs_seed42.json").write_text(
    json.dumps(dict(note=__doc__.strip(), thresholds={k: v[1] for k, v in MODELS.items()},
                    bootstrap_rounds=ROUNDS, analyses=report), indent=2) + "\n", encoding="utf-8")
print("\n-> results/pooled_val_test_v1_vs_seed42.json")

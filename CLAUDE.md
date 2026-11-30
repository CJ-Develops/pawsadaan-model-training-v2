# PawSaDaan Model Training v2 — working context

Retraining the cat re-identification embedding model for PawSaDaan, a TNVR
cat-monitoring system (Capstone, Group 10, BSIT 3-2, PUP CICS; Django backend +
FastAPI embedding service). The model maps a cat photo to an L2-normalized
embedding; two photos match when cosine similarity ≥ a calibrated threshold.
README.md has setup commands and the split table; this file records decisions,
state, and what to do next.

## Sibling folders (all under `C:\Users\John Arcilla\Documents`)

| Folder | Role |
|---|---|
| `pawsadaan-model-training-v2/` | **this repo** — new training + evaluation |
| `pawsadaan-ai-service-v2/` | FastAPI similarity service. `model_loader.py` loads DINOv2 v1 from `weights/` and **hardcodes `BUNDLE_SHA256`** (update it for a new export). Live on **Azure Container Apps** (`pawsadaan-ai.purplesea-0a13ae08.eastasia.azurecontainerapps.io`, `/health` is public); verified 2026-11-11 it serves DINOv2 v1 (sha `3bde378a…`). Its `render.yaml` is a Render config, and the deployed `/health` service name differs from local `main.py`, so confirm which source Azure builds from before redeploying. |
| `pawsadaan-backend/`, `pawsadaan-render/` | Django app; stores embeddings. Embedding dimension is a contract with it. Its `EXACT_PHOTO_SIMILARITY = 0.98` duplicate cutoff was measured on DINOv2 v1 — recalibrate when the model changes. |
| `PawSaDaan Source Folder/` | Raw + collated photos. Dataset in use: `PawSaDaan AI Training Collated v2`. `hellostreetcat/` was deleted (Stage 2 unused). |

The old `pawsadaan-model-training/` (ResNet50) and `pawsadaan-ai-service/` folders were deleted by
the user after DINOv2 v1 was deployed; mentions of them below are historical.

## Why retrain (decided with the user, 2026-09-23 to 09-25)

- Deployed models are ImageNet ResNet50-based: `pawsadaan_refinement_v2` (512-d) and an
  exploratory 50/50 ensemble (2560-d, "HelloStreetCat 50/50; administrator review required").
- refinement_v2's own metadata: recall 0.65 at ~1% FPR, measured on the same validation
  split used to pick its threshold → optimistic; ~35% of true matches missed.
- Old checkpoints were trained on a different manifest than v2, so they cannot be scored
  fairly on v2's validation/test cats (possible leakage). Honest numbers require retraining.

## Decisions

- **Backbone: DINOv2 ViT-S/14 — confirmed 2026-09-25** (`timm`
  `vit_small_patch14_dinov2.lvd142m`, `img_size=224`; 384-d CLS → 512-d projection). Won the
  frozen baseline and, decisively, the trained ResNet50 control (see "Backbone comparison").
  Train the last 4 blocks + norm + head; backbone LR 3e-5 (1e-5–1e-4 all fine), head LR 1e-3.
  ResNet50 control code stays (`--backbone resnet50`) for the write-up; no need to re-run it.
- MegaDescriptor was considered and set aside (likely CC BY-NC license, wildlife-focused).
- **Pipeline: DINOv2 init → Stage 3 PawSaDaan fine-tune → threshold on validation → report
  test once. Stage 2 (Hello Street Cat pre-training) was tested and DROPPED on 2026-09-25:** it
  made Stage 3 worse on both seeds (see "Stage 2 ablation"). `train_stage2.py` and
  `train_stage3.py --init` stay for the write-up; don't re-run unless HSC data changes.
- **Loss/batching:** metric learning (ArcFace preferred), P×K batches (e.g. 8 cats × 4 photos),
  batch ~32 (6 GB VRAM). 512-d output.
- **Mixed precision is suspect on this GPU:** fp16 autocast makes ResNet50 output NaN at batch
  ≥ 32 on the GTX 1660 SUPER (cuDNN 9.7; fine with cuDNN disabled; DINOv2 fp16 was fine), and a
  quick timing showed no fp16 speedup. evaluate.py runs fp32. Re-test (with warm-up) before
  using AMP in training; always check losses/embeddings for NaN.
- **Photos are never copied** into this repo; they are read from the Source Folder via the
  manifest `image_path` (relative to `SOURCE_ROOT` in `config.py`).
- **Commits:** the user commits; don't commit unless asked.

## Done

1. Workspace + git repo created (initial files staged, **not committed** — user reviews/commits).
2. `venv/` (Python 3.13): torch 2.7.1+cu128, torchvision 0.22.1, timm 1.0.30, pandas,
   scikit-learn, tqdm. CUDA verified on GTX 1660 SUPER (6 GB).
3. v2 manifests frozen into `manifests/` with hashes in `FROZEN.json`; all referenced images
   exist and match their SHA-256. `.gitattributes` marks `manifests/*` as `-text` so Git does
   not alter line endings (would break the hash check).
4. `data.py` smoke test: all 4,592 images decode to 3×224×224, 0 failures; train /
   validation / test / decoy identities are disjoint.
5. `models.py` (frozen baselines only: `resnet50` = torchvision IMAGENET1K_V2, same as the
   service; `dinov2_vits14`, `dinov2_vits14_reg4` via timm, CLS token) and `evaluate.py`.
   Protocol: roled cats (Dolly, Snow / Kring, Tyler) use eval_role → group `cross_session`;
   others hash-split per cat (`sha256(SEED:image_path)`, first half gallery) → group
   `session_unknown` (likely same-day, optimistic). Gallery + 44 decoy cats (323 photos).
   Top-k ranks cats by best gallery photo; mAP over photos; verification = all query×gallery
   photo pairs. `single_reference` = one gallery photo per cat (the app compares against one
   CatProfile photo). Bootstrap CIs resample cats. `--split test` requires `--allow-test`.
6. `data.cached_images` (decode once → uint8 tensors in `runs/cache/`; eval cache reproduces
   eval_transform exactly), `models.EmbeddingModel` (backbone → Linear 512 → BN → L2; backbone
   BN frozen) + `ArcFace` (s=30, m=0.3), `train_stage3.py` (P×K 8×4, AdamW, 1-epoch warm-up +
   cosine, 30 epochs, fp32, best epoch by validation mAP → `runs/<name>/best.pt` + report),
   `compare.py` (paired cat-bootstrap of B − A). Grid: `runs/grid_stage3.sh`, `runs/seeds_stage3.sh`.

## Frozen baselines (PawSaDaan validation, 2026-09-25; 96 queries, 12 cats, 423 gallery photos / 56 cats)

| model | top-1 [95% CI] | top-5 | mAP | TPR@FPR1% | AUC | cross-session top-1 (15 q, 2 cats) | 1-ref top-1 |
|---|---|---|---|---|---|---|---|
| resnet50 | 0.906 [0.84, 0.96] | 0.979 | 0.549 | 0.393 | 0.898 | 0.800 | 0.500 |
| dinov2_vits14 | 0.906 [0.75, 0.99] | 0.990 | 0.599 | 0.440 | 0.941 | 0.533 | 0.552 |
| dinov2_vits14_reg4 | 0.885 [0.71, 0.99] | 1.000 | 0.579 | 0.403 | 0.935 | 0.400 | 0.583 |

HSC validation (8 cats, front→top): resnet50 top-1 0.517 / AUC 0.733; dinov2_vits14 0.652 / 0.851.
Reading: DINOv2 is better on the ranking-free metrics (mAP, AUC, TPR) and on HSC; top-1 is a
tie within wide CIs. Cross-session (2 cats) is too small to decide anything. Frozen verification
is weak for both (TPR@1% ≈ 0.4) — expected before metric-learning training. Decision: proceed
with `dinov2_vits14` (plain; reg4 showed no gain).

## Backbone comparison — Stage 3 only, no Stage 2 (PawSaDaan validation, 2026-09-25)

Same grid for both: backbone LR {1e-5, 3e-5, 1e-4, 3e-4}, seed 42. Best validation mAP per LR:
DINOv2 0.814 / **0.821** / 0.793 / 0.748; ResNet50 (layer4) 0.655 / 0.660 / 0.691 / **0.709**.
Every DINOv2 LR beat every ResNet50 LR. Best LR re-run with seeds 1, 2 (mean ± SD of 3 seeds):

| backbone (LR) | mAP | top-1 | TPR@FPR1% | AUC | 1-ref top-1 | 1-ref TPR@1% | cross-session mAP |
|---|---|---|---|---|---|---|---|
| DINOv2 (3e-5) | **0.808 ± 0.011** | 0.955 ± 0.051 | **0.744 ± 0.023** | 0.958 ± 0.025 | 0.764 | **0.753** | 0.443 |
| ResNet50 (3e-4) | 0.694 ± 0.014 | 0.938 ± 0.028 | 0.623 ± 0.020 | 0.940 ± 0.023 | 0.625 | 0.580 | 0.313 |

Paired test, seed-42 runs (`results/compare_*`): DINOv2 − ResNet50 mAP +0.112 [+0.074, +0.159],
TPR@1% +0.146 [+0.057, +0.188], 1-ref TPR@1% +0.229 [+0.011, +0.330]; top-1 tie. Caveats: LR and
epoch picked on the same validation cats (both models equally optimistic); cross-session = 2 cats.
Both overfit after ~15 epochs (train loss → ~0.001, val mAP drifts down) — consider 20 epochs or
stronger augmentation. Seed-to-seed spread (~0.01–0.02 mAP) is the noise floor for later ablations:
compare runs over ≥ 2 seeds, not single runs.

## Stage 2 ablation — DINOv2, PawSaDaan validation, 2026-09-25 (`runs/stage2_ablation.sh`)

Stage 2 = 20 epochs ArcFace on HSC train (38 cats, 1,885 photos), epoch picked on PawSaDaan
validation mAP; then Stage 3 from it (`--init`). Best-epoch validation mAP:

| seed | Stage 3 only (reference) | Stage 2 → Stage 3, LR 3e-5 (matched) | Stage 2 → Stage 3, LR 1e-5 | Stage 2 alone |
|---|---|---|---|---|
| 42 | **0.821** (TPR@1% 0.766) | 0.799 (0.731) | 0.783 (0.685) | 0.686 (epoch 7/20) |
| 1 | **0.802** (0.745) | 0.778 (0.711) | 0.778 (0.712) | 0.659 (epoch 2/20) |

Stage 2 lowered mAP by ~0.02 on both seeds (≈ 2× the seed spread), also TPR@1% and 1-ref top-1.
Stage 2 alone peaks within a few epochs, then HSC-specific learning hurts PawSaDaan transfer:
HSC photos are fixed-camera, often top-down; PawSaDaan are phone photos. Decision: drop it.

## Final model — exported 2026-09-25 (TEST SPLIT HAS BEEN USED; do not re-evaluate to tune)

`exports/dinov2-vits14-arcface-pawsadaan-v1.pt` (+ `.json`; .pt gitignored) from
`runs/stage3_dinov2_vits14_d4_lr3e-05/best.pt` (seed 42, epoch 13) via `calibrate_and_export.py`.
Architecture `dinov2-vits14-linear-bn-l2`, 512-d, service preprocessing (parity cosine 1.0000).
Bundle loads with `weights_only=True`; rebuilt-from-bundle embeddings match the checkpoint.
**match_threshold = 0.5165** (user chose ≈0.52): validation, one reference per cat, max TPR at
pairwise FPR ≤ 1% (same rule as refinement_v2).

| split (one reference per cat, threshold 0.5165) | recall | pairwise FPR | precision | reports falsely flagged vs 55 other cats |
|---|---|---|---|---|
| validation (calibration) | 0.740 | 0.97% | 0.58 | 47.9% |
| **test (once)** | **0.655** | **0.74%** | 0.62 | 27.4% |

Test, full protocol (113 queries, 12 cats + 44 decoys): top-1 0.956, top-5 1.000, mAP 0.791,
TPR@FPR1% 0.630, AUC 0.975; cross-session (Kring, Tyler; 20 queries) top-1 1.000, mAP 0.854.
Validation → test drop (recall 0.74 → 0.65) is the expected selection optimism. Not directly
comparable to refinement_v2's 0.648 recall (its own, optimistic validation split, other data).
Full report: `results/final_test_stage3_dinov2_vits14_d4_lr3e-05.json`.

**vs. the deployed models on the same v2 test cats** (2026-09-25; checked: no v2 validation/test
cat was in the old models' training set; 9/12 v2 test cats were old test cats; each model at its
own threshold, one reference per cat):

| model | top-1 | mAP | TPR@FPR1% | recall @ own thr | pairwise FPR @ own thr | reports falsely flagged |
|---|---|---|---|---|---|---|
| refinement_v2 (deployed, thr 0.5449) | 0.796 | 0.600 | 0.434 | 0.620 | 2.19% | 54.0% |
| ensemble 50/50 (thr 0.8128) | 0.770 | 0.564 | 0.382 | 0.177 | 0.05% | 2.7% |
| **new DINOv2 v1 (thr 0.5165)** | **0.956** | **0.791** | **0.630** | **0.655** | **0.74%** | **27.4%** |

Paired cat-bootstrap on test, new − refinement_v2: mAP [+0.10, +0.31], top-1 [+0.03, +0.33],
TPR@1% [+0.08, +0.36] (all P(new>old) = 1.00). refinement_v2's threshold no longer holds its
promised 1% FPR on new cats (2.2%). This supersedes the "cannot be scored fairly" note above.

**Backbone control on test** (scored after DINOv2 was locked and exported; nothing tuned;
`results/final_test_backbone_control_resnet50_vs_dinov2.json`): identically trained ResNet50
(`runs/stage3_resnet50_d1_lr0.0003`, own validation threshold 0.6089) vs DINOv2 v1 — top-1
0.805 vs 0.956, mAP 0.539 vs 0.792, TPR@FPR1% 0.409 vs 0.630, AUC 0.904 vs 0.975, recall at own
threshold 0.389 vs 0.655 (pairwise FPR 0.69% vs 0.74%), cross-session top-1 0.45 vs 1.00.
Paired CIs (DINOv2 − ResNet50): mAP [+0.13, +0.38], top-1 [+0.05, +0.29], TPR@1% [+0.12, +0.35].

## Data update — November 2026 batch, re-frozen 2026-11-11 (all results above use the OLD manifests)

- User supplied `Pictures/NOV CAT PICS` (56 folders, 1,142 photos, mostly Messenger/Facebook
  downloads without EXIF dates). Audit found same-cat folders under different names (identical
  photos); the user resolved them (Oris/Hazel removed; Guardo→Rosalie, KIRO+Jolee→Elle,
  Clara→Westie, Allie→Xue). No overlap with existing cats or photos.
- `03_TRAINING_PREPARATION/add_batch_2026-11-11.py` copied 957 unique photos (dropped 129
  exact/near copies, cosine > 0.98 with v1) → 44 primary cats (926 photos) + 5 limited decoys
  (Elio, Fox, Nigel, Perri, Thea; < 8 photos). Provenance: `batch_2026-11-11_provenance.csv`.
  Pre-batch manifests + `identity_splits.csv` backed up in `manifests_v4_before_nov_batch/`.
- Split (user chose option A): new cats 28 train / 8 validation / 8 test; existing cats keep
  their split. Now train 81 cats / 1,629 photos, validation 19 / 318, test 20 / 330,
  decoys 49 / 352. Cross-session still only Dolly, Snow (val), Kring, Tyler (test).
- The 2026-09-29 upstream identity correction is now in: `missing_identity_03` (was validation)
  = Magnolia (train), so **v1's validation numbers and threshold were slightly optimistic**;
  v1's test numbers are unaffected. Tokyo/Nyx shared photo set aside.
- `create_split_manifests.py` keeps the old HSC manifest when `hellostreetcat/` is missing;
  `freeze_manifests.py` skips HSC image verification in that case.
- New runs/results use the `data2_` prefix so old result files are not overwritten
  (`runs/data2_stage3.sh`; `data2_v1_reference` = v1 checkpoint re-scored on new validation).

Validation results on the new data (19 cats, 158 queries, + 49 decoy cats), v1 recipe unchanged:

| model | mAP | top-1 | TPR@FPR1% | AUC | 1-ref top-1 | 1-ref TPR@1% | best epoch |
|---|---|---|---|---|---|---|---|
| v1 (deployed, re-scored) | 0.779 | 0.975 | 0.709 | 0.982 | 0.696 | 0.671 | — |
| data2 seed 42 | 0.825 | 0.937 | **0.798** | 0.978 | 0.747 | **0.810** | 30/30 |
| data2 seed 1 | **0.835** | **0.981** | 0.744 | 0.982 | **0.797** | 0.747 | 14/30 |

Paired cat-bootstrap vs v1 (`results/compare_*data2*`): seed 1 mAP +0.056 [+0.021, +0.095],
top-1 tie, TPR@1% +0.035 [−0.009, +0.098]; seed 42 mAP +0.045 [−0.010, +0.097], top-1 −0.038
[−0.121, +0.013], TPR@1% +0.089 [+0.012, +0.155], 1-ref TPR@1% +0.139 [+0.042, +0.223].
Both seeds beat v1 on mAP (~3× the seed noise). Seed 42's top-1 drop is the 15 cross-session
queries (Dolly, Snow): 0.60 vs 1.00. By the pre-set rule (validation mAP) seed 1 is the export
candidate; the user picks before the one-time test run (only one checkpoint may be tested).

**v2 test result (2026-11-11, user chose seed 1; TEST SPLIT USED for v2 and for v1 re-score):**
`exports/dinov2-vits14-arcface-pawsadaan-v2.pt` (sha `57e99154…`), threshold 0.4906 (validation).
On the new test split (20 cats, 168 queries, 49 decoys) v2 does **not** beat v1:

| test, new split | mAP | top-1 | TPR@1% | 1-ref TPR@1% | recall @ own thr | pairwise FPR | reports falsely flagged |
|---|---|---|---|---|---|---|---|
| v1 (deployed, thr 0.5165) | 0.780 | 0.970 | 0.631 | 0.702 | 0.720 | 1.11% | 40.5% |
| v2 seed 1 (thr 0.4906) | 0.761 | 0.941 | 0.650 | 0.696 | 0.631 | 0.59% | 24.4% |

Paired (v2 − v1): mAP −0.019 [−0.060, +0.015], top-1 −0.030 [−0.078, +0.013], TPR@1% +0.019
[−0.069, +0.090] → a tie / slightly worse. Diagnostic breakdown (`runs/data2_test_breakdown.py`,
nothing selected from it): original 12 test cats mAP 0.776 → 0.730 (worse), November 8 test cats
0.789 → 0.824 (better). Reading: the validation gain was partly selection optimism; the November
batch (Messenger photos, many same-session bursts) shifted the model toward that photo style.
**Decision pending with the user; recommended: do not deploy v2, keep v1.** Don't try more
variants against this test split — judge on validation; the test split is now used.

**Seed 42 on test — EXPLORATORY (user asked after seeing seed 1's test result, so it is selected
on test; `results/exploratory_test_data2_dinov2_lr3e-05_seed42.json`, nothing exported):**
val threshold 0.4700; test mAP 0.799, top-1 0.976, TPR@1% 0.705, 1-ref TPR@1% 0.708; at threshold
recall 0.708, pairwise FPR 0.86%, reports falsely flagged 41.7%. Cross-session (Kring, Tyler,
20 q): mAP 0.949, 1-ref top-1 1.00 (v1 0.849 / 0.70). Paired vs v1: mAP +0.019 [−0.015, +0.051],
TPR@1% +0.074 [−0.018, +0.157], all CIs include 0. Seed 42 − seed 1 on test: mAP +0.039
[+0.000, +0.076] → **seed-to-seed variance (~0.04 test mAP) is as large as the v1→v2 effect.**
A seed-42 deployment would need confirmation on fresh, unused cats first.

**Pooled evidence, seed 42 vs v1 (`runs/data2_pooled_seed42_vs_v1.py`,
`results/pooled_val_test_v1_vs_seed42.json`; both splits already used → supporting evidence only).**
Each model at its own threshold, one reference per cat; seed42 − v1 [95% CI]:
pooled 39 cats: mAP +0.032 [+0.003, +0.063], found +0.064 [+0.000, +0.136] (0.693 → 0.758),
1-ref TPR@1% +0.064 [+0.003, +0.129], pairwise FPR equal (~1%), top-1 −0.015 [−0.056, +0.015].
Validation-only gains are large (epoch picked there → optimistic); test-only is a tie.
November cats (16): mAP +0.077 [+0.032, +0.122], found +0.130 — the gain lives here. Original
cats (19): tie on everything (no loss, unlike seed 1). Different-day (4 cats, 35 q): 1-ref top-1
0.46 → 0.69, but full-gallery top-1 1.00 → 0.83 (Dolly/Snow); too few cats to conclude.
Reading: modest, probably real gain in the app's one-reference matching, no group clearly worse.

**Biggest lever found: more reference photos per cat (`runs/data2_levers.py`, validation only).**
Cat score = best of its first k gallery photos; threshold re-set per variant at cat-level FPR ≤ 1%.
Recall@1% / top-1, all 158 val queries: v1 k=1 0.671/0.696 → k=3 0.886/0.886 → k=5 0.886/0.930;
seed 42 k=1 0.810/0.747 → k=3 0.924/0.873 → k=5 0.962/0.886. Different-day only (Dolly, Snow,
15 q): v1 k=1 0.20/0.13 → k=3 0.73/0.60 → k=5 0.80/0.87. Flip TTA and a seed-1+seed-42 ensemble
gave ~nothing. → The app's one-photo-per-CatProfile design costs far more accuracy than the model
does; multi-reference matching needs a backend change + a threshold calibrated for k.

**Multi-photo matching tested (2026-11-11, `runs/data2_multiref_test.py`,
`results/final_test_multiref_k5.json`).** User chose option C (admin uploads + confirmed
sightings) and up to 5 photos per cat (min 3), fixed before the run. Thresholds from validation
(cat-level false-match ≤ 1%, best of up to 5 photos): **v1 0.5693, seed 42 0.5357**. Test, once
(20 cats, 168 q, 69 gallery cats):

| setup | matches found | right cat first | false-match rate | different-day found / first |
|---|---|---|---|---|
| today: v1, 1 photo, 0.5165 | 0.720 | 0.762 | 1.11% | 0.55 / 0.70 |
| v1, ≤ 5 photos (clean) | 0.881 (+0.161 [+0.079, +0.246]) | 0.952 (+0.190 [+0.088, +0.308]) | 1.09% | 0.55 / 1.00 |
| seed 42, ≤ 5 photos (exploratory) | 0.887 (+0.167 [+0.077, +0.251]) | 0.946 (+0.185 [+0.078, +0.314]) | 0.83% | 0.85 / 1.00 |

Success target (≥ 85% found at ~1% false matches) met. Reports with some wrong cat above the
threshold stay ~40% (advisory candidate list). Different-day = Kring, Tyler only. Plan: backend
multi-photo change in `pawsadaan-backend` + seed 42 deployed together, one re-embed.

**v2 = seed 42, exported 2026-11-11** (user decision: deploy with multi-photo matching):
`exports/dinov2-vits14-arcface-pawsadaan-v2.pt` sha `2b2c5847e7cea1f1…`, model_version
`dinov2-vits14-arcface-pawsadaan-v2-2b2c5847e7cea1f1`, match_threshold (1 photo vs 1 photo)
0.4699667692184448, `profile_match.threshold` (best of ≤ 5 photos) 0.5356748104095459. Exported
with `calibrate_and_export.py --export-with-recorded-test` (no new test run; embeds the
exploratory/multiref/pooled result files). Seed 1's export moved to `exports/not_deployed/`.
- **Azure facts:** container app `pawsadaan-ai` (rg `pawsadaan-ai-rg`, 1 CPU / 2 GiB) runs image
  `cac846fd5e98acr.azurecr.io/pawsadaan-ai:dinov2-v1`, pushed from this PC 2026-09-30 (local tag
  `pawsadaan-ai:local`). Its code is the OLD deleted `pawsadaan-ai-service` (generic loader, no
  hardcoded sha; `MODEL_WEIGHTS_PATH` set in the image), NOT `pawsadaan-ai-service-v2`.
  `deploy/Dockerfile.azure-v2` builds `:dinov2-v2` FROM that image + v2 weights (code unchanged;
  rollback = v1 tag). Local test passed (`deploy/check_service.py`: health contract + /embed
  cosine 1.000000 vs bundle on 12 photos).
- **Exact-copy cutoff (backend `EXACT_PHOTO_SIMILARITY` 0.98):** `deploy/exact_copy_cutoff.py`,
  318 val photos, copies = JPEG q95/85/70, 75%/50% resize, PNG. At 0.98: v1 misses 16 copies,
  blocks 6 distinct pairs; v2 misses 10, blocks 6 (those pairs ≥ 0.9975 are burst near-copies).
  v2 is at least as good → **keep 0.98**.

**Backend multi-photo change (2026-11-11, `pawsadaan-backend` branch `feature/multi-photo-matching`,
NOT committed — the user commits):** `cats.CatPhoto` (+ migration `cats.0007_cat_extra_photos`,
must be applied to TiDB at deploy), best-photo scoring in `sightings/ai.py` (`find_matches`,
`preview_sighting_duplicates`), new setting `AI_PROFILE_MATCH_THRESHOLD`, admin upload/remove on
the cat profile, "This is <cat>" (`sightings:confirm_cat`) + `cats:photo_replace` (user chose:
admin picks which photo to replace), both embedding commands cover extra photos. Docs in the
backend's `sightings/README.md` + `AGENTS.md`; tests `sightings/test_multi_photo.py`.
Deploy order: push `:dinov2-v2` image → update container app → backend deploy + migrate +
settings (`AI_MODEL_VERSION`, `AI_MATCH_THRESHOLD`, `AI_PROFILE_MATCH_THRESHOLD`) →
`migrate_cat_embeddings --apply --backup-path …` → admins add photos.

**False-alarm problem found in user testing (2026-11-12; local service was still v1, thr 0.5165).**
Volunteers saw clearly different cats flagged. Cause: thresholds are calibrated per PAIR (1% of
wrong pairs), but one photo is compared with ~50 reports and every cat, so a wrong match is shown
for most photos of a cat not in the system. `deploy/alarm_rate.py`, `deploy/dialog_rule.py`
(validation; test as check): wrong match shown for a NEW cat — profile check v1 @0.5165 65%,
v2 @0.5357 41%; report check v1 @0.5165 27%, v2 @0.4700 32%. Thresholds for ≤ 10% wrong (val):
v2 profile 0.715 (correct top match 65% val / 58% test when the cat has photos), v2 report 0.575
(60% / 54%); v1 profile 0.69 (75% / 71%), v1 report 0.595 (51% / 51%). A margin rule (top − 2nd)
barely helped. At low false-alarm targets v1 and v2 are close on the profile check — don't claim
v2 wins there. Levers proposed to the user: per-report threshold calibration, location filter
(compare only with nearby reports/colonies — fewer candidates → fewer false alarms), softer wording.

**Confirmation plan (agreed with the user 2026-11-11; rule fixed BEFORE seeing any confirmation
data):** user collects a new batch of ~10–15 never-used cats, each photographed on ≥ 2 different
days (original camera files, kept OUTSIDE the dataset — never trained on). Protocol: earlier day =
gallery (one reference per cat, as in the app), later day = queries; gallery also holds the 49
decoys + all validation/test cats. Score v1 (thr 0.5165) and seed 42 (thr 0.4700, from
validation) **once**, nothing tuned. **Deploy seed 42 only if** its different-day mAP and its
one-reference recall at its threshold are both ≥ v1's, and its pairwise FPR at threshold is
≤ 1.5%. Otherwise keep v1. Report the paired CIs either way.

## Data facts (from the manifests frozen 2026-09-25; see the November update above for counts)

- `stage2_rows(split)`: HSC rows with `include=1`. Train 1885 imgs/38 cats, val 248/8, test 618/8.
  HSC val/test rows carry `eval_role` gallery (front view) / query (top view).
- `stage3_rows(split, include_supplemental=False)`: PawSaDaan `primary` rows (supplemental
  adds `supplemental_for_primary`, 105 train photos). Train 932/53, val 196/12, test 223/12.
- `distractor_rows()`: 323 imgs / 44 limited-identity cats (`split=auxiliary_holdout`) —
  gallery decoys only, never train on them.
- Cross-session evaluation is thin: only Dolly, Snow (validation) and Kring, Tyler (test) have
  two known capture sessions; their rows carry `eval_role` gallery/query. Everything else has
  `capture_group=unknown`. 73 cats are listed in `pawsadaan_session_collection_needed.csv`.
- Manifest paths are relative to `SOURCE_ROOT`. Preprocessing (`config.PREPROCESS`) matches the
  AI service: resize 232 → center crop 224, ImageNet mean/std, EXIF transpose.

## Next steps

**Current (2026-11-11): v2 retrain on the November data.** `runs/data2_stage3.sh` → compare
`data2_dinov2_*` against `data2_v1_reference` on the new validation (≥ 2 seeds). If v2 wins:
`calibrate_and_export.py` (new threshold, test once on the 20 new-split test cats, also score v1
on that test set for a paired comparison), export as `dinov2-vits14-arcface-pawsadaan-v2`, then
deploy (weights + `BUNDLE_SHA256` + Azure redeploy + backend `AI_MODEL_VERSION` + re-embed +
recalibrate the 0.98 duplicate cutoff). The list below is the original plan (mostly done).

1. **(User, optional but recommended)** photograph the 24 validation/test cats on a new day,
   re-run upstream `create_split_manifests.py`, then `python freeze_manifests.py --force`.
   Do this before baselines so first numbers use the better test set.
2. ~~`evaluate.py` + frozen baselines~~, ~~backbone comparison~~ (done; see tables). If the
   manifests are re-frozen, re-run the baselines and the DINOv2 Stage 3 reference runs.
3. ~~Stage 2 ablation~~ (done: dropped; see table). Shared loop now lives in `training.py`.
4. ~~`--supplemental` test~~ (done, 2026-09-25, `runs/supplemental.sh`): +105 photos (1,037 vs
   932) gave validation mAP 0.800 vs 0.821 (seed 42) and 0.800 vs 0.802 (seed 1); TPR@1% 0.706 /
   0.736 vs 0.766 / 0.745. No gain → train on primary photos only. Final Stage 3 recipe:
   DINOv2 ViT-S/14, last 4 blocks, backbone LR 3e-5, 30 epochs (best epoch), primary photos,
   no Stage 2. Candidate for export: `runs/stage3_dinov2_vits14_d4_lr3e-05/best.pt` (seed 42).
   Untried: fewer epochs / stronger augmentation (overfits after ~15 epochs).
5. ~~`calibrate_and_export.py`~~ (done; see "Final model"). Refuses a second test run for the
   same checkpoint (`results/final_test_<run>.json` exists).
6. Service integration (next): in `pawsadaan-ai-service`, add `timm` to requirements and a
   loader branch for architecture `dinov2-vits14-linear-bn-l2` (timm model from bundle metadata,
   `pretrained=False`, Linear 384→512 no bias → BatchNorm1d → L2; `strict=True`), copy the bundle
   into `weights/`, set `MODEL_WEIGHTS_PATH`. Dimension stays 512 (Django unchanged), but
   `model_version` changes, so **re-embed every stored cat photo** (backend refuses mixed versions).

## Rules that protect result honesty

- Never tune anything (threshold, epochs, hyperparameters) on the test split.
- Never train on validation, test, or decoy cats.
- Never edit files in `manifests/` by hand; re-freeze with `--force` and re-run baselines.
- Split by cat (already enforced) — never by individual photo.

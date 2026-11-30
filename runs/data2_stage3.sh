#!/usr/bin/env bash
# Retrain on the 2026-11-11 manifests (81 train / 19 validation / 20 test cats + 49 decoys).
# v1 reference first (same checkpoint, re-scored on the new validation cats), then the v1
# recipe (DINOv2 ViT-S/14, last 4 blocks, backbone LR 3e-5, 30 epochs) over two seeds.
# Run names start with data2_ so no earlier result file is overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe

mkdir -p runs/data2_v1_reference
cp -n runs/stage3_dinov2_vits14_d4_lr3e-05/best.pt runs/data2_v1_reference/best.pt
"$PY" evaluate.py --model runs/data2_v1_reference/best.pt

"$PY" train_stage3.py --backbone dinov2_vits14 --backbone-lr 3e-5 --seed 42 --name data2_dinov2_lr3e-05_seed42
"$PY" train_stage3.py --backbone dinov2_vits14 --backbone-lr 3e-5 --seed 1 --name data2_dinov2_lr3e-05_seed1
echo DONE

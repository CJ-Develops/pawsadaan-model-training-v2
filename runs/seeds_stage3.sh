#!/bin/bash
# Seed check: best LR of each backbone from grid_stage3.sh, seeds 1 and 2 (42 already run).
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
for seed in 1 2; do
  venv/Scripts/python train_stage3.py --backbone dinov2_vits14 --backbone-lr 3e-5 --seed $seed 2>&1 | tr '\r' '\n' | grep -v "cache \|Warning\|^ *$"
  venv/Scripts/python train_stage3.py --backbone resnet50 --backbone-lr 3e-4 --seed $seed 2>&1 | tr '\r' '\n' | grep -v "cache \|Warning\|^ *$"
done

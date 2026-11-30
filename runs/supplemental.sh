#!/bin/bash
# Stage 3 DINOv2 with supplemental_for_primary train photos (+105), seeds 42 and 1.
# Reference (primary only): stage3_dinov2_vits14_d4_lr3e-05 (+ _seed1).
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
for seed in 42 1; do
  venv/Scripts/python train_stage3.py --backbone-lr 3e-5 --supplemental --seed $seed 2>&1 | tr '\r' '\n' | grep -v "cache \|Warning\|^ *$"
done

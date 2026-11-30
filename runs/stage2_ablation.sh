#!/bin/bash
# Stage 2 ablation on DINOv2: HSC pre-training -> Stage 3, seeds 42 and 1.
# Reference (no Stage 2): stage3_dinov2_vits14_d4_lr3e-05 (+ _seed1, _seed2).
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
run() { venv/Scripts/python "$@" 2>&1 | tr '\r' '\n' | grep -v "cache \|Warning\|^ *$"; }
for seed in 42 1; do
  s2=stage2_dinov2_vits14_d4_lr3e-05; [ $seed != 42 ] && s2=${s2}_seed$seed
  run train_stage2.py --seed $seed
  run train_stage3.py --seed $seed --backbone-lr 3e-5 --init runs/$s2/best.pt
  run train_stage3.py --seed $seed --backbone-lr 1e-5 --init runs/$s2/best.pt
done

#!/bin/bash
# Backbone comparison: same LR grid for both backbones, 30 epochs, seed 42.
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
for lr in 1e-05 3e-05 0.0001 0.0003; do
  for b in dinov2_vits14 resnet50; do
    venv/Scripts/python train_stage3.py --backbone $b --backbone-lr $lr 2>&1 | tr '\r' '\n' | grep -v "cache \|Warning\|^ *$"
  done
done

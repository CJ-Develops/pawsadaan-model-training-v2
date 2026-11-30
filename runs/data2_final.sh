#!/usr/bin/env bash
# Final step for v2 (user picked seed 1 on 2026-11-11 after validation only):
# calibrate on validation, test ONCE, export v2; score locked v1 on the same test; paired test comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
"$PY" calibrate_and_export.py runs/data2_dinov2_lr3e-05_seed1/best.pt --allow-test \
    --version dinov2-vits14-arcface-pawsadaan-v2
"$PY" runs/data2_v1_test.py
"$PY" compare.py runs/data2_v1_reference/best.pt runs/data2_dinov2_lr3e-05_seed1/best.pt --split test --allow-test
echo DONE

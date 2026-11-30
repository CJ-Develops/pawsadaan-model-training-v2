"""Recalibrate the backend's EXACT_PHOTO_SIMILARITY (copy detection) for an exported model.

Same idea as the v1 measurement in pawsadaan-backend/AGENTS.md (v1: re-encoded/resized copies
>= 0.99344, distinct same-cat photos <= 0.96286, cutoff 0.98): on validation photos,
  * copies: each photo re-saved as JPEG q95/q85/q70, resized to 75% and 50%, and as PNG
    -> lowest similarity of a copy to its original (should stay ABOVE the cutoff);
  * distinct: different photos of the same cat (different bytes)
    -> highest similarity (should stay BELOW the cutoff).
Uses the service preprocessing. Read-only.

    python deploy/exact_copy_cutoff.py exports/dinov2-vits14-arcface-pawsadaan-v2.pt
"""
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))
from check_service import Net  # noqa: E402
from config import SOURCE_ROOT  # noqa: E402
from data import stage3_rows  # noqa: E402

bundle_path = Path(sys.argv[1])
bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
net = Net(bundle["backbone"]); net.load_state_dict(bundle["state_dict"], strict=True); net.eval().cuda()
tf = ResNet50_Weights.IMAGENET1K_V2.transforms()


def variants(image):
    out = []
    for q in (95, 85, 70):
        buf = io.BytesIO(); image.save(buf, "JPEG", quality=q); out.append(Image.open(buf).convert("RGB"))
    for scale in (0.75, 0.5):
        out.append(image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                                Image.Resampling.BILINEAR))
    buf = io.BytesIO(); image.save(buf, "PNG"); out.append(Image.open(buf).convert("RGB"))
    return out


@torch.inference_mode()
def embed(images):
    return net(torch.stack([tf(i) for i in images]).cuda()).cpu()


rows = stage3_rows("validation")
orig, copy_min, cats, shas = [], [], [], []
for row in rows:
    with Image.open(SOURCE_ROOT / row["image_path"]) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    e = embed([image] + variants(image))
    orig.append(e[0]); copy_min.append(float((e[1:] @ e[0]).min()))
    cats.append(row["identity"]); shas.append(row["sha256"])
E = torch.stack(orig); S = (E @ E.T).numpy()
by_cat = defaultdict(list)
for i, c in enumerate(cats):
    by_cat[c].append(i)
distinct = [S[i, j] for idx in by_cat.values() for a, i in enumerate(idx) for j in idx[a + 1:]
            if shas[i] != shas[j]]
copy_min = np.array(copy_min); distinct = np.array(distinct)
print(f"{bundle_path.name}: {len(rows)} validation photos, {len(by_cat)} cats")
print(f"copies (re-encoded/resized): lowest {copy_min.min():.5f}, 1st percentile {np.percentile(copy_min, 1):.5f}")
print(f"distinct same-cat photos: highest {distinct.max():.5f}, 99.9th pct {np.percentile(distinct, 99.9):.5f}, "
      f"pairs >= 0.98: {(distinct >= 0.98).sum()} of {len(distinct)}")
for cutoff in (0.97, 0.975, 0.98, 0.985, 0.99):
    print(f"  cutoff {cutoff}: copies missed {(copy_min < cutoff).sum()}/{len(copy_min)}, "
          f"distinct photos wrongly blocked {(distinct >= cutoff).sum()}/{len(distinct)}")
top = np.argsort(-distinct)[:5]
print("highest distinct pairs:", [round(float(distinct[t]), 5) for t in top])

"""Check a running AI service against an exported bundle (default: local Docker test container).

  * /health reports the bundle's model version, 512 dims, threshold and sha256;
  * /embed on N validation photos returns L2-normalized 512-d vectors that match the bundle run
    directly in Python with the service preprocessing (cosine >= 0.9999).

    python deploy/check_service.py --url http://127.0.0.1:8011 --token local-test-token
"""
import argparse
import hashlib
import io
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import SOURCE_ROOT  # noqa: E402
from data import stage3_rows  # noqa: E402


class Net(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = timm.create_model(backbone["timm_model"], pretrained=False, num_classes=0,
                                          img_size=backbone["img_size"])
        self.head = nn.Sequential(nn.Linear(backbone["feature_dimensions"], 512, bias=False), nn.BatchNorm1d(512))

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


def get(url, token=None, data=None, headers=None):
    request = urllib.request.Request(url, data=data, headers={**(headers or {}),
                                     **({"X-PawSaDaan-AI-Token": token} if token else {})})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8011")
    p.add_argument("--token", required=True)
    p.add_argument("--bundle", type=Path, default=ROOT / "exports" / "dinov2-vits14-arcface-pawsadaan-v2.pt")
    p.add_argument("--photos", type=int, default=12)
    a = p.parse_args()
    sha = hashlib.sha256(a.bundle.read_bytes()).hexdigest()
    bundle = torch.load(a.bundle, map_location="cpu", weights_only=True)
    for _ in range(60):
        try:
            health = get(a.url + "/health"); break
        except OSError:
            time.sleep(2)
    else:
        sys.exit("service did not come up")
    expected_version = f"{bundle['model_version_base']}-{sha[:16]}"
    checks = {"model_version": health.get("model_version") == expected_version,
              "bundle_sha256": health.get("bundle_sha256") == sha,
              "dimensions": health.get("dimensions") == 512,
              "match_threshold": health.get("match_threshold") == bundle["match_threshold"]}
    print("health:", json.dumps({k: health.get(k) for k in ("model_version", "dimensions", "match_threshold")}))
    print("health checks:", checks)

    net = Net(bundle["backbone"]); net.load_state_dict(bundle["state_dict"], strict=True); net.eval()
    tf = ResNet50_Weights.IMAGENET1K_V2.transforms()
    rows = stage3_rows("validation")[:: max(1, len(stage3_rows("validation")) // a.photos)][: a.photos]
    worst = 1.0
    for row in rows:
        path = SOURCE_ROOT / row["image_path"]
        raw = path.read_bytes()
        ctype = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"photo\"\r\n"
                f"Content-Type: {ctype}\r\n\r\n").encode() + raw + f"\r\n--{boundary}--\r\n".encode()
        out = get(a.url + "/embed", a.token, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        served = torch.tensor(out["embedding"])
        with Image.open(io.BytesIO(raw)) as im, torch.inference_mode():
            local = net(tf(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0))[0]
        cos = float(served @ local)
        worst = min(worst, cos)
        assert len(out["embedding"]) == 512 and abs(float(served.norm()) - 1) < 1e-3
        assert out["model_version"] == expected_version
    checks["embed_parity"] = worst >= 0.9999
    print(f"/embed on {len(rows)} validation photos: min cosine vs bundle = {worst:.6f}")
    print("ALL OK" if all(checks.values()) else f"FAILED: {checks}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()

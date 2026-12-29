"""Precompute LORM training inputs with the frozen LHM teacher.

For each selected DeepFashion-MultiModal image:
  1. SMPL-X shape (betas) from LHM's pose estimator, on the full image. Shared by teacher and student.
  2. LHM-style crop (bbox x1.1, pad to 5:3, height 1024) -> crops/<stem>.png. Same crop for student.
  3. Head bbox on the crop (LHM's VGGHead detector) -> used for both teacher and student head input.
  4. Teacher (frozen LHM-500M-HF) canonical Gaussians rendered from 24 horizontal 360-degree views
     -> teacher/<stem>.npy, uint8 (24, 512, 512, 3). These are R_clean in Eq 4.

Run (lhm env, cwd third_party/LHM):
  TORCHDYNAMO_DISABLE=1 python ../../scripts/lorm_prep.py --data /var/tmp/thomas/dfmm_lorm
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from crowdgs import lhm_wrap as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/var/tmp/thomas/dfmm_lorm")
    ap.add_argument("--model", default=os.path.join(W.LHM_ROOT, "..", "..", "checkpoints", "LHM-500M-HF"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = a.device
    torch.cuda.set_device(dev)

    from engine.pose_estimation.pose_estimator import PoseEstimator
    from LHM.utils.face_detector import FaceDetector
    pose = PoseEstimator("./pretrained_models/human_model_files/", device=dev)
    face = FaceDetector("./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd", device=dev)
    model = W.build_lhm(a.model, device="cpu")
    for name in ("encoder", "fine_encoder"):            # frozen encoders in bf16 to fit 12 GB
        getattr(model, name).to(torch.bfloat16)
    model.to(dev)
    model.eval()                                           # LHM.train() returns None, so no chaining
    model.requires_grad_(False)
    cams = W.orbit_cameras(device=dev)

    names = json.load(open(os.path.join(a.data, "selection.json")))["chosen"]
    if a.limit:
        names = names[: a.limit]
    for d in ("crops", "teacher", "meta"):
        os.makedirs(os.path.join(a.data, d), exist_ok=True)
    skipped = {}
    t0 = time.time()
    for i, n in enumerate(names):
        stem = n[:-4]
        if os.path.exists(os.path.join(a.data, "teacher", stem + ".npy")):
            continue
        ip = os.path.join(a.data, "images", stem + ".png")
        rgb = np.array(Image.open(ip).convert("RGB"))
        mask = np.array(Image.open(os.path.join(a.data, "masks", stem + ".png")))
        try:
            sp = pose(ip)
        except TypeError:          # LHM bug: 0 or >1 humans detected -> SMPLXOutput without ratio
            skipped[stem] = "pose: not exactly one human"
            continue
        if sp.ratio <= 0.4:                                      # LHM skips these too
            skipped[stem] = f"body ratio {sp.ratio:.2f}"
            continue
        crop, box = W.preprocess(rgb, mask)                       # (1,3,1024,w)
        crop_u8 = (crop[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        try:
            hb = face(torch.from_numpy(crop_u8).permute(2, 0, 1))
            hb = [int(v) for v in hb]
        except Exception as e:                                     # no head found
            skipped[stem] = f"face: {e}"
            continue
        head = W.head_tensor(crop_u8, hb).to(dev)
        canon = W.canonical_smplx(np.asarray(sp.beta), dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gs, qp, sm = W.reconstruct(model, crop.to(dev), head, canon)
        with torch.no_grad():
            views = W.render(model, gs, qp, sm, cams, list(range(24)))
        np.save(os.path.join(a.data, "teacher", stem + ".npy"),
                (views.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8))
        Image.fromarray(crop_u8).save(os.path.join(a.data, "crops", stem + ".png"))
        np.savez(os.path.join(a.data, "meta", stem + ".npz"), betas=np.asarray(sp.beta),
                 box=np.asarray(box), head_bbox=np.asarray(hb), ratio=sp.ratio)
        if i % 20 == 0:
            print(f"[{i}/{len(names)}] {time.time() - t0:.0f}s", flush=True)
    json.dump(skipped, open(os.path.join(a.data, "prep_skipped.json"), "w"), indent=1)
    print(f"done, skipped {len(skipped)}")


if __name__ == "__main__":
    main()

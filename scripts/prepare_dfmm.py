"""Select frontal full-body images from DeepFashion-MultiModal for LORM training.

Replaces the paper's 1,002 frontal HuGe100K images (not obtainable).
Output: <out>/images/*.png (RGB, white background), <out>/masks/*.png (0/255),
<out>/selection.json (candidates, chosen list, criteria).

Usage: python -I scripts/prepare_dfmm.py [--src DIR] [--out DIR] [--n 1002] [--seed 0]
"""
import argparse
import json
import pathlib

import numpy as np
from PIL import Image

FACE, HAIR, FOOTWEAR = 14, 13, 11
VIEWS = ("1_front", "4_full")


def load_kp(path):
    out = {}
    for line in open(path):
        p = line.split()
        if p:
            out[p[0]] = np.array(p[1:], dtype=np.int64)
    return out


def check(seg, vis, cfg):
    """Return (ok, reason, stats). seg: HxW label map, vis: 21 visibility codes."""
    h, w = seg.shape
    person = seg > 0
    area = person.mean()
    face = (seg == FACE).sum() / max(person.sum(), 1)
    ys, xs = np.nonzero(person)
    stats = dict(area=float(area), face_frac=float(face),
                 top=int(ys.min()), bottom=int(ys.max()), left=int(xs.min()), right=int(xs.max()))
    if (vis == 2).sum() > cfg.max_missing_kp:
        return False, "keypoints_missing", stats
    if face < cfg.min_face_frac:
        return False, "no_face", stats
    if not (seg == FOOTWEAR).any():
        return False, "no_feet", stats
    if ys.min() <= cfg.border or ys.max() >= h - 1 - cfg.border:
        return False, "cut_at_border", stats
    if area < cfg.min_area:
        return False, "too_small", stats
    return True, "ok", stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/var/tmp/thomas/DeepFashion-MultiModal")
    ap.add_argument("--out", default="/var/tmp/thomas/dfmm_lorm")
    ap.add_argument("--n", type=int, default=1002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_missing_kp", type=int, default=0)
    ap.add_argument("--min_face_frac", type=float, default=0.005)
    ap.add_argument("--min_area", type=float, default=0.08)
    ap.add_argument("--border", type=int, default=2)
    cfg = ap.parse_args()

    src, out = pathlib.Path(cfg.src), pathlib.Path(cfg.out)
    vis = load_kp(src / "keypoints/keypoints_vis.txt")
    segs = sorted((src / "segm").glob("*_segm.png"))
    cands, reasons = [], {}
    for sp in segs:
        name = sp.name.replace("_segm.png", ".jpg")
        if not any(f"_{v}" in name for v in VIEWS):
            reasons["view"] = reasons.get("view", 0) + 1
            continue
        if name not in vis:
            reasons["no_kp"] = reasons.get("no_kp", 0) + 1
            continue
        seg = np.array(Image.open(sp))
        ok, why, stats = check(seg, vis[name], cfg)
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            cands.append(dict(name=name, **stats))
    rng = np.random.default_rng(cfg.seed)
    chosen = sorted(rng.choice(len(cands), size=min(cfg.n, len(cands)), replace=False).tolist())
    chosen = [cands[i] for i in chosen]

    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for c in chosen:
        img = np.array(Image.open(src / "images" / c["name"]).convert("RGB"))
        seg = np.array(Image.open(src / "segm" / c["name"].replace(".jpg", "_segm.png")))
        m = seg > 0
        img[~m] = 255
        stem = c["name"][:-4]
        Image.fromarray(img).save(out / "images" / f"{stem}.png")
        Image.fromarray((m * 255).astype(np.uint8)).save(out / "masks" / f"{stem}.png")
    json.dump(dict(criteria=vars(cfg), counts=reasons, n_candidates=len(cands),
                   chosen=[c["name"] for c in chosen]), open(out / "selection.json", "w"), indent=1)
    print("counts:", reasons)
    print(f"candidates {len(cands)}, chosen {len(chosen)} -> {out}")


if __name__ == "__main__":
    main()

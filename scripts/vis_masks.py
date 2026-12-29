"""Draw training masks (Supp A) and eval masks on one image.

Usage: python -I scripts/vis_masks.py IMAGE [--out outputs/masks.png] [--n 4]
Needs checkpoints/mediapipe/pose_landmarker_heavy.task for keypoints + person mask.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from crowdgs.occlusion import (MediaPipeBodyKeypoints, apply_occlusion,
                               sample_eval_mask, sample_training_mask)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=str(ROOT / "outputs/masks.png"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--model", default=str(ROOT / "checkpoints/mediapipe/pose_landmarker_heavy.task"))
    a = ap.parse_args()

    rgb = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    kp, seg = MediaPipeBodyKeypoints(a.model)(rgb)
    person = (seg > 0.5).astype(np.uint8) if seg is not None else None

    row1 = [rgb] + [apply_occlusion(rgb, sample_training_mask(rgb.shape[:2], kp, rng=s).mask)
                    for s in range(a.n)]
    tiles = [np.hstack(row1)]
    if person is not None and person.any():
        row2 = [np.dstack([person * 255] * 3).astype(np.uint8)]
        for i, (kind, r) in enumerate([("rect", 0.2), ("rect", 0.4), ("bezier", 0.4), ("bezier", 0.6)][: a.n]):
            m, got = sample_eval_mask(person, r, kind, rng=i)
            img = apply_occlusion(rgb, m)
            cv2.putText(img, f"{kind} {got:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            row2.append(img)
        row2 += [np.zeros_like(rgb)] * (len(row1) - len(row2))
        tiles.append(np.hstack(row2))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR))
    print(f"keypoints: {0 if kp is None else len(kp)}  saved: {out}")


if __name__ == "__main__":
    main()

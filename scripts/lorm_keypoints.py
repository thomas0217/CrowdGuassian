"""MediaPipe body keypoints (head excluded, Supp A) on the LORM crops, for ellipse occlusions.

Run with the project .venv:  python -I scripts/lorm_keypoints.py --data /var/tmp/thomas/dfmm_lorm
Writes kp/<stem>.npy, shape (K, 2) in crop pixel coords (K may be 0).
"""
import argparse
import pathlib
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from crowdgs.occlusion import MediaPipeBodyKeypoints  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/var/tmp/thomas/dfmm_lorm")
    ap.add_argument("--model", default=str(ROOT / "checkpoints/mediapipe/pose_landmarker_heavy.task"))
    a = ap.parse_args()
    d = pathlib.Path(a.data)
    (d / "kp").mkdir(exist_ok=True)
    det = MediaPipeBodyKeypoints(a.model, segmentation=False)
    n_new, n_empty = 0, 0
    for p in sorted((d / "crops").glob("*.png")):
        out = d / "kp" / (p.stem + ".npy")
        if out.exists():
            continue
        kp, _ = det(np.array(Image.open(p).convert("RGB")))
        np.save(out, np.asarray(kp, dtype=np.float32).reshape(-1, 2))
        n_new += 1
        n_empty += len(kp) == 0
    print(f"new {n_new}, without keypoints {n_empty}")


if __name__ == "__main__":
    main()

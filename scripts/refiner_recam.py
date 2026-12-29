"""Recompute the hemisphere cameras of existing scenes (after a change of HEMI_* in crowdgs/scenes.py)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from crowdgs import scenes as S  # noqa: E402

root = "/var/tmp/thomas/refiner_data"
for k in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    d = os.path.join(root, f"scene_{k:03d}")
    sc = json.load(open(os.path.join(d, "scene.json")))
    people = [dict(pos=np.array(p["pos"])) for p in sc["people"]]
    cams = dict(np.load(os.path.join(d, "cams.npz")))
    cams["c2w"], cams["K"] = S.hemisphere_cameras(S.scene_center(people))
    np.savez(os.path.join(d, "cams.npz"), **cams)
    print(k, "dist", round(float(np.linalg.norm(cams["c2w"][0][:3, 3] - S.scene_center(people))), 2))

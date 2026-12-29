"""CrowdRefiner training data (paper §4.1): 114 THuman2.1 multi-person scenes x 126 hemisphere views,
each with a GT scan render, a coarse Stage-1 LORM 3DGS render and an SMPL-X normal map.

Stages (lhm env, cwd third_party/LHM, TORCHDYNAMO_DISABLE=1):
  layout  place 2-6 refiner-split people per scene, cameras          -> <root>/scene_XXX/scene.json, cams.npz
  gt      input photo (front camera, people occlude each other), per-person isolated input renders,
          126 GT renders and SMPL-X normal maps                       -> input.png, ids.png, person_k.png, gt/, normal/
  coarse  LORM on each person's occluded crop (P1 crop, GT fit pose), all people's Gaussians
          rasterised together                                        -> coarse/, coarse_input.png, coarse_meta.json

  python ../../scripts/refiner_data.py layout
  python ../../scripts/refiner_data.py gt --scenes 0-113
  python ../../scripts/refiner_data.py coarse --lora /var/tmp/thomas/lorm_runs/A_P1_V24/lora_02000.pt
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
from crowdgs import scenes as S  # noqa: E402
from crowdgs import thuman as T  # noqa: E402

ROOT = "/var/tmp/thomas/refiner_data"
N_SCENES, N_TRAIN = 114, 91          # paper §4.1


def sdir(root, k):
    return os.path.join(root, f"scene_{k:03d}")


def scene_range(spec):
    lo, hi = (int(x) for x in spec.split("-")) if "-" in spec else (int(spec), int(spec))
    return range(lo, hi + 1)


def save_png(path, x):
    """x: float tensor/array in [0,1], (H,W,3) or (H,W,4)."""
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy()
    Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8)).save(path)


def load_scene(root, k):
    d = sdir(root, k)
    sc = json.load(open(os.path.join(d, "scene.json")))
    for p in sc["people"]:
        p["A"], p["b"] = np.array(p["A"]), np.array(p["b"])
        p["fit"] = {kk: np.array(v, np.float32) for kk, v in p["fit"].items()}
    return sc, dict(np.load(os.path.join(d, "cams.npz")))


# ------------------------------------------------------------------ layout

def stage_layout(a):
    pool = list(T.load_split()["refiner"])
    np.random.default_rng(a.seed).shuffle(pool)
    rng = np.random.default_rng(a.seed + 1)
    for k in range(N_SCENES):
        d = sdir(a.root, k)
        os.makedirs(d, exist_ok=True)
        people = []
        while len(people) < 2:
            people = S.layout_scene(pool, rng)
        verts = [S.scan_verts(p["sid"]) @ p["A"].T + p["b"] for p in people]
        in_c2w, in_K = S.input_camera(people, verts)
        hemi_c2w, hemi_K = S.hemisphere_cameras(S.scene_center(people))
        json.dump(dict(scene=k, split="train" if k < N_TRAIN else "test", people=[
            dict(sid=p["sid"], A=p["A"].tolist(), b=p["b"].tolist(), pos=p["pos"].tolist(),
                 fit={kk: np.asarray(v).tolist() for kk, v in p["fit"].items()}) for p in people]),
            open(os.path.join(d, "scene.json"), "w"), indent=1)
        np.savez(os.path.join(d, "cams.npz"), in_c2w=in_c2w, in_K=in_K, in_hw=np.array(S.INPUT_HW),
                 c2w=hemi_c2w, K=hemi_K, hw=np.array([S.HEMI_SIZE, S.HEMI_SIZE]))
        print(f"scene {k}: {len(people)} people {[p['sid'] for p in people]}, input dist "
              f"{np.linalg.norm(in_c2w[:3, 3] - S.scene_center(people)):.2f} m, pool left {len(pool)}", flush=True)


# ------------------------------------------------------------------ gt

def stage_gt(a):
    dev = a.device
    for k in scene_range(a.scenes):
        d = sdir(a.root, k)
        if os.path.exists(os.path.join(d, "normal", "125.png")):
            continue
        t0 = time.time()
        sc, cams = load_scene(a.root, k)
        meshes, smplx_v = [], []
        for p in sc["people"]:
            m, _ = T.load_scan(p["sid"], dev)
            A = torch.as_tensor(p["A"], dtype=torch.float32, device=dev)
            b = torch.as_tensor(p["b"], dtype=torch.float32, device=dev)
            meshes.append(m.update_padded(m.verts_padded() @ A.T + b))
            smplx_v.append(S.smplx_forward(p["fit"])[0])
        faces = S.smplx_layer().faces
        with torch.no_grad():
            hw = tuple(int(x) for x in cams["in_hw"])
            layers = [S.render_textured(m, cams["in_c2w"], cams["in_K"], hw, dev) for m in meshes]
            rgb, ids = S.composite(layers)
            save_png(os.path.join(d, "input.png"), rgb)
            Image.fromarray((ids.cpu().numpy() + 1).astype(np.uint8)).save(os.path.join(d, "ids.png"))  # 0 = bg
            for i, (r, z) in enumerate(layers):                 # isolated person, RGBA (alpha = own silhouette)
                save_png(os.path.join(d, f"person_{i}.png"), torch.cat([r, torch.isfinite(z)[..., None].float()], -1))
            save_png(os.path.join(d, "normal_input.png"), S.render_normals(smplx_v, faces, cams["in_c2w"], cams["in_K"], hw, dev))
            os.makedirs(os.path.join(d, "gt"), exist_ok=True)
            os.makedirs(os.path.join(d, "normal"), exist_ok=True)
            hw = tuple(int(x) for x in cams["hw"])
            for v in range(len(cams["c2w"])):
                rgb, ids = S.composite([S.render_textured(m, cams["c2w"][v], cams["K"], hw, dev) for m in meshes])
                save_png(os.path.join(d, "gt", f"{v:03d}.png"), torch.cat([rgb, (ids >= 0)[..., None].float()], -1))
                save_png(os.path.join(d, "normal", f"{v:03d}.png"),
                         S.render_normals(smplx_v, faces, cams["c2w"][v], cams["K"], hw, dev))
        del meshes
        torch.cuda.empty_cache()
        print(f"[gt] scene {k} ({len(sc['people'])} people) {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ coarse (LORM)

def stage_coarse(a):
    from crowdgs import lhm_wrap as W
    from LHM.models.rendering.gs_renderer import Camera, GaussianModel
    from LHM.utils.face_detector import FaceDetector
    sys.path.insert(0, os.path.dirname(__file__))
    from eval_thuman import load_model, person_mask
    dev = a.device
    torch.cuda.set_device(dev)
    face = FaceDetector("./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd", device=dev)
    model = load_model(a)
    rend = model.renderer
    rend.device = torch.device(dev)          # set by forward_single_batch in LHM; we call forward_single_view directly

    def intr4(K):
        m = torch.eye(4, device=dev)
        m[:3, :3] = torch.as_tensor(K, device=dev)
        return m

    def draw(gs, c2w, K, hw):
        cam = Camera.from_c2w(torch.as_tensor(c2w, device=dev), intr4(K), hw[0], hw[1])
        out = rend.forward_single_view(gs, cam, torch.ones(3, device=dev))
        return torch.cat([out["comp_rgb"].float().clamp(0, 1), out["comp_mask"].float().clamp(0, 1)], -1)

    for k in scene_range(a.scenes):
        d = sdir(a.root, k)
        if os.path.exists(os.path.join(d, "coarse", "125.png")):
            continue
        t0 = time.time()
        sc, cams = load_scene(a.root, k)
        photo = np.array(Image.open(os.path.join(d, "input.png")))
        ids = np.array(Image.open(os.path.join(d, "ids.png"))).astype(int) - 1
        posed, meta = [], []
        for i, p in enumerate(sc["people"]):
            iso = np.array(Image.open(os.path.join(d, f"person_{i}.png")))
            pm = person_mask(iso[..., 3])                                  # full silhouette (P1 crop box)
            occ = np.where((ids == i)[..., None], photo, 255).astype(np.uint8)   # others / hidden parts -> white
            visible = float((ids == i).sum() / max((iso[..., 3] > 127).sum(), 1))
            crop, _ = W.preprocess(occ, pm)
            clean, _ = W.preprocess(iso[..., :3], pm)
            crop_u8 = (crop[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            clean_u8 = (clean[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            try:                                                             # head bbox from the clean crop, as in eval
                hb = [int(v) for v in face(torch.from_numpy(clean_u8).permute(2, 0, 1))]
            except Exception as e:
                hb = None
                meta.append(dict(sid=p["sid"], error=f"face: {e}"))
                print(f"  scene {k} person {i} ({p['sid']}): face detection failed, skipped", flush=True)
                continue
            head = W.head_tensor(crop_u8, hb).to(dev)
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gs, qp, sm = W.reconstruct(model, crop.to(dev), head,
                                               W.canonical_smplx(p["fit"]["betas"].reshape(-1), dev))
                data = {kk: v for kk, v in sm.items() if kk in ("betas", "transform_mat_neutral_pose")}
                data.update(T.lhm_pose_from_fit(p["fit"], 1, dev))
                g = rend.animate_gs_model(gs[0], qp[0], rend.get_single_batch_smpl_data(data, 0))[0][0]
            posed.append(g)
            meta.append(dict(sid=p["sid"], visible=visible, head_bbox=hb))
            Image.fromarray(crop_u8).save(os.path.join(d, f"crop_{i}.png"))
        with torch.no_grad():
            cat = lambda f: torch.cat([getattr(g, f) for g in posed], 0)
            gs_all = GaussianModel(xyz=cat("xyz"), opacity=cat("opacity"), rotation=cat("rotation"),
                                   scaling=cat("scaling"), shs=cat("shs"), use_rgb=posed[0].use_rgb)
            save_png(os.path.join(d, "coarse_input.png"),
                     draw(gs_all, cams["in_c2w"], cams["in_K"], tuple(int(x) for x in cams["in_hw"])))
            os.makedirs(os.path.join(d, "coarse"), exist_ok=True)
            hw = tuple(int(x) for x in cams["hw"])
            for v in range(len(cams["c2w"])):
                save_png(os.path.join(d, "coarse", f"{v:03d}.png"), draw(gs_all, cams["c2w"][v], cams["K"], hw))
        json.dump(dict(lora=a.lora, people=meta), open(os.path.join(d, "coarse_meta.json"), "w"), indent=1)
        print(f"[coarse] scene {k} ({len(posed)}/{len(sc['people'])} people) {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["layout", "gt", "coarse"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--scenes", default=f"0-{N_SCENES - 1}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--encoder_device", default="")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "checkpoints", "LHM-500M-HF"))
    ap.add_argument("--lora", default="/var/tmp/thomas/lorm_runs/A_P1_V24/lora_02000.pt")
    a = ap.parse_args()
    a.model = os.path.abspath(a.model)
    {"layout": stage_layout, "gt": stage_gt, "coarse": stage_coarse}[a.stage](a)


if __name__ == "__main__":
    main()

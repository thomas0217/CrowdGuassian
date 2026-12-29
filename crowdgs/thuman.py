"""THuman2.1 helpers: splits, SMPL-X fits, orbit cameras, unlit textured-mesh rendering.

Coordinate frame: SMPL-X model space (y up, metres). THuman scans satisfy
scan_vertices ~= SMPLX(params incl. transl) * scale (THuman2.1 release.py), so dividing the scan
by `scale` puts it in the same frame as SMPL-X / LHM posed with the fit.
"""
import json
import math
import os
import pickle

import numpy as np
import torch

SCAN_ROOT = "/var/tmp/thomas/THuman2.1/model"
FIT_ROOT = "/var/tmp/thomas/THuman2.1_smplx/smplx"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPLIT_PATH = os.path.join(REPO, "data", "thuman_split.json")


def all_ids():
    return sorted(d for d in os.listdir(SCAN_ROOT) if d.isdigit())


def make_split(n_eval=500, seed=0):
    """Eval ids (Table 1/2 protocol) and the disjoint rest (CrowdRefiner scenes)."""
    ids = all_ids()
    rng = np.random.default_rng(seed)
    ev = sorted(rng.choice(ids, size=n_eval, replace=False).tolist())
    rest = sorted(set(ids) - set(ev))
    return dict(seed=seed, n_total=len(ids), eval=ev, refiner=rest)


def load_split():
    return json.load(open(SPLIT_PATH))


def load_fit(sid):
    p = pickle.load(open(os.path.join(FIT_ROOT, sid, "smplx_param.pkl"), "rb"))
    return {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}


def world_up(sid):
    """Scan up axis. Verified on all 2445 fits: ids 0000-0525 (THuman2.0 part) are y-up
    (526/526), ids >= 0526 are z-up (1918/1919; the exception 2430 is a leaning pose)."""
    return np.array([0.0, 1.0, 0.0]) if int(sid) < 526 else np.array([0.0, 0.0, 1.0])


def front_dir(fit, up):
    """Body facing direction (SMPL-X +z through global_orient), projected onto the plane
    perpendicular to `up`, unit length."""
    from scipy.spatial.transform import Rotation as R
    f = R.from_rotvec(fit["global_orient"].reshape(3)).apply([0.0, 0.0, 1.0])
    f = f - up * np.dot(f, up)
    return f / np.linalg.norm(f)


def orbit_c2w(center, front, up, n_views=24, dist=3.0):
    """OpenCV camera-to-world matrices on a circle around `up`; view 0 faces the body front.
    Rotating `front` about `up` by theta: front*cos + (up x front)*sin. For up=+y this is the
    same orbit as before (position center + dist*(sin a, 0, cos a))."""
    up = np.asarray(up, float)
    side = np.cross(up, front)
    out = []
    for i in range(n_views):
        t = 2 * math.pi * i / n_views
        pos = center + dist * (math.cos(t) * front + math.sin(t) * side)
        z = center - pos
        z /= np.linalg.norm(z)
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos
        out.append(m)
    return np.stack(out).astype(np.float32)


def intrinsics(size=512, focal=700.0):
    K = np.eye(3, dtype=np.float32)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = K[1, 2] = size / 2
    return K


def load_scan(sid, device):
    """Textured scan in SMPL-X space (divided by the fit scale) as a pytorch3d Meshes."""
    from pytorch3d.io import load_objs_as_meshes
    fit = load_fit(sid)
    mesh = load_objs_as_meshes([os.path.join(SCAN_ROOT, sid, f"{sid}.obj")], device=device)
    mesh = mesh.update_padded(mesh.verts_padded() / float(fit["scale"].reshape(-1)[0]))
    return mesh, fit


def render_mesh(mesh, c2ws, K, size, device, chunk=1):
    """Unlit (albedo) render, white background. Returns rgb (V,H,W,3) and alpha (V,H,W) in [0,1]."""
    from pytorch3d.renderer import (AmbientLights, BlendParams, HardPhongShader, Materials,
                                    MeshRasterizer, MeshRenderer, RasterizationSettings)
    from pytorch3d.utils import cameras_from_opencv_projection
    w2c = torch.linalg.inv(torch.as_tensor(c2ws, device=device))
    raster = RasterizationSettings(image_size=size, blur_radius=0.0, faces_per_pixel=1,
                                   bin_size=0, max_faces_per_bin=None)
    lights = AmbientLights(ambient_color=((1.0, 1.0, 1.0),), device=device)
    mats = Materials(ambient_color=((1.0, 1.0, 1.0),), diffuse_color=((0.0, 0.0, 0.0),),
                     specular_color=((0.0, 0.0, 0.0),), device=device)
    rgbs, alphas = [], []
    for s in range(0, len(w2c), chunk):
        m = w2c[s:s + chunk]
        n = len(m)
        Kt = torch.as_tensor(K, device=device).expand(n, 3, 3)
        cams = cameras_from_opencv_projection(m[:, :3, :3], m[:, :3, 3], Kt,
                                              torch.tensor([[size, size]], device=device).expand(n, 2))
        r = MeshRenderer(MeshRasterizer(cameras=cams, raster_settings=raster),
                         HardPhongShader(device=device, cameras=cams, lights=lights, materials=mats,
                                         blend_params=BlendParams(background_color=(1.0, 1.0, 1.0))))
        img = r(mesh if n == 1 else mesh.extend(n))
        rgbs.append(img[..., :3].clamp(0, 1))
        alphas.append((img[..., 3] > 0).float())
    return torch.cat(rgbs), torch.cat(alphas)


SMPLX_ROOT = os.path.join(REPO, "checkpoints", "pretrained_models", "human_model_files")
_HAND_MEAN = None


def hand_means():
    """SMPL-X hand mean poses (45,) each. THuman2.1 fits use the neutral model with
    flat_hand_mean=False; LHM uses flat_hand_mean=True, so LHM hand pose = fit hand pose + mean
    (checked: vertices match mesh_smplx.obj to 1e-6)."""
    global _HAND_MEAN
    if _HAND_MEAN is None:
        d = np.load(os.path.join(SMPLX_ROOT, "smplx", "SMPLX_NEUTRAL.npz"), allow_pickle=True)
        _HAND_MEAN = (d["hands_meanl"].astype(np.float32).reshape(45),
                      d["hands_meanr"].astype(np.float32).reshape(45))
    return _HAND_MEAN


def lhm_pose_from_fit(fit, n_views, device, expr_dim=100):
    """Posed SMPL-X dict in LHM's layout, (1, V, ...) for V identical views.

    The camera moves (orbit c2w); the body stays in the fit pose with the fit global_orient and
    transl, so the result lives in the same frame as the scan divided by scale."""
    lm, rm = hand_means()
    t = lambda a, *shape: torch.as_tensor(np.asarray(a, np.float32).reshape(*shape), device=device) \
        .expand(1, n_views, *shape).contiguous()
    expr = np.zeros(expr_dim, np.float32)
    e = fit["expression"].reshape(-1)
    expr[:len(e)] = e
    return dict(
        root_pose=t(fit["global_orient"], 3), trans=t(fit["transl"], 3),
        body_pose=t(fit["body_pose"], 21, 3), jaw_pose=t(fit["jaw_pose"], 3),
        leye_pose=t(fit["leye_pose"], 3), reye_pose=t(fit["reye_pose"], 3),
        lhand_pose=t(fit["left_hand_pose"].reshape(45) + lm, 15, 3),
        rhand_pose=t(fit["right_hand_pose"].reshape(45) + rm, 15, 3),
        expr=t(expr, expr_dim))
